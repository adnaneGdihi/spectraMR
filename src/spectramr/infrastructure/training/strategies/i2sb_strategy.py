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

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .stochastic_interpolants_step import velocity_term
from .stochastic_interpolants_strategy import StochasticInterpolantsStrategy

_BLOCH_KNOBS = ("lambda_bloch", "bloch_cache_resolution")


class BridgeVelocityLossMixin(InlineObjectiveMixin):
    """The bridge velocity-matching step; subclasses add a penalty via ``_manifold_terms``.

    Hosted on :class:`StochasticInterpolantsStrategy`, whose forward and image fold it keeps.
    """

    @staticmethod
    def _interpolant_source(batch: Any, input_batch: Any, x1: torch.Tensor) -> torch.Tensor:
        """The bridge start ``x0``: a published ``source`` endpoint, else Gaussian noise.

        The arm declares a noise-to-image bridge, so a missing source is the design, not
        an error; training and validation share this one owner.
        """
        if read_batch_field(batch, "source") is None:
            return torch.randn_like(x1)
        return StochasticInterpolantsStrategy._interpolant_source(batch, input_batch, x1)

    def _manifold_terms(self) -> tuple[LossTerm, ...]:
        """Penalties on the endpoint estimate added to the velocity loss; none for plain I2SB."""
        return ()

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (velocity_term(self, "loss_sb_velocity"), *self._manifold_terms())

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        gen = getattr(self.env, "generator", None)
        if gen is None:
            raise RuntimeError(f"{type(self).__name__}: env.generator is None.")

        x1 = self._prepared_target(step.target_batch)
        x0 = self._interpolant_source(batch, step.input_batch, x1)

        t = self._draw_time(x1)  # ty: ignore[missing-attribute]
        z = torch.randn_like(x1)
        sigma_t = self._sigma(t)
        sigma_dot = self._sigma_dot(t)

        i_t = (1 - t) * x0 + t * x1 + sigma_t * z
        return PreparedInputs(
            i_t,
            batch_context={
                "gen": gen,
                "t": t,
                "x0": x0,
                "z": z,
                "sigma_dot": sigma_dot,
                "true_velocity": (x1 - x0) + sigma_dot * z,
                "target": x1,
            },
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        # The regressed velocity carries sigma_dot * z; left in, the manifold and declared image
        # losses keep a floor at the exact velocity and pull the field off its own target.
        ctx = prepared.batch_context
        x1_hat = ctx["x0"] + prediction.output - ctx["sigma_dot"] * ctx["z"]
        return LossInputs(pred=x1_hat, target=ctx["target"])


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
