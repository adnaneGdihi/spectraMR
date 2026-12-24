"""Plain I2SB bridge (Liu et al. 2023, *I2SB: Image-to-Image Schrodinger Bridge*).

``i_t = (1-t) x0 + t x1 + sigma(t) z`` with target velocity ``(x1 - x0) + sigma'(t) z``; ``x0`` is
the batch ``source`` endpoint when published, else Gaussian noise. :class:`BridgeVelocityLossMixin`
is the one owner of that velocity loss; the Bloch-manifold variant reuses it and adds its penalty
through :meth:`BridgeVelocityLossMixin._manifold_term`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as torch_functional

from spectramr.data.batch_types import read_batch_field

from .stochastic_interpolants_strategy import StochasticInterpolantsStrategy

_BLOCH_KNOBS = ("lambda_bloch", "bloch_cache_resolution")


class BridgeVelocityLossMixin:
    """The bridge velocity-matching step; subclasses add a penalty via ``_manifold_term``."""

    @staticmethod
    def _interpolant_source(batch: Any, input_batch: Any, x1: torch.Tensor) -> torch.Tensor:
        """The bridge start ``x0``: a published ``source`` endpoint, else Gaussian noise.

        The arm declares a noise-to-image bridge, so a missing source is the design, not
        an error; training and validation share this one owner.
        """
        if read_batch_field(batch, "source") is None:
            return torch.randn_like(x1)
        return StochasticInterpolantsStrategy._interpolant_source(batch, input_batch, x1)

    def _manifold_term(self, x1_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(weighted term, raw term)`` added to the velocity loss, or ``None`` for plain I2SB."""
        return None

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        batch = self._resolve_legacy_batch(input_batch, kwargs)
        gen = getattr(self.env, "generator", None)
        if gen is None:
            raise RuntimeError(f"{type(self).__name__}: env.generator is None.")

        x1 = self._prepared_target(target_batch)
        x0 = self._interpolant_source(batch, input_batch, x1)

        b = x1.shape[0]
        t = torch.rand(b, device=x1.device).view(b, *([1] * (x1.dim() - 1)))
        z = torch.randn_like(x1)
        sigma_t = self._sigma(t)
        sigma_dot = self._sigma_dot(t)

        i_t = (1 - t) * x0 + t * x1 + sigma_t * z
        true_velocity = (x1 - x0) + sigma_dot * z

        # Signature introspection, never except-TypeError, so an in-forward TypeError propagates.
        pred = gen(i_t, t.flatten()) if self._generator_accepts_time(gen) else gen(i_t)

        velocity_loss = torch_functional.mse_loss(pred, true_velocity)

        # x0 + b_theta estimates x1 (the drift part of the velocity).
        x1_hat = x0 + pred
        total = velocity_loss
        components = {"loss_sb_velocity": velocity_loss.detach()}
        term = self._manifold_term(x1_hat)
        if term is not None:
            weighted, raw = term
            total = total + weighted
            components["loss_bloch_manifold"] = raw.detach()
        aux = self._apply_builder_image_losses(x1_hat, x1, components)
        if aux is not None:
            total = total + aux
        return {"loss_total": total, **components}


class I2SBStrategy(BridgeVelocityLossMixin, StochasticInterpolantsStrategy):
    """Plain I2SB bridge. It has no Bloch term, so a Bloch knob or block raises."""

    capabilities = replace(StochasticInterpolantsStrategy.capabilities, paradigm="i2sb")

    #: Declared per class: the parent's ownership flags describe its own loss, not this one.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(self, env: Any, **kwargs: Any) -> None:
        stray = [k for k in _BLOCH_KNOBS if k in kwargs]
        if stray:
            raise ValueError(
                f"I2SBStrategy has no Bloch-manifold term, so {stray} cannot apply; "
                "use bloch_schrodinger_bridge for the penalty."
            )
        super().__init__(env=env, **kwargs)
        if getattr(self.config.training, "schrodinger_bridge", None) is not None:
            raise ValueError(
                "training.schrodinger_bridge (lambda_bloch / bloch_cache_resolution) belongs to "
                "bloch_schrodinger_bridge; plain i2sb has no Bloch term. Remove the block or "
                "select bloch_schrodinger_bridge."
            )


__all__ = ["BridgeVelocityLossMixin", "I2SBStrategy"]
