"""Cross-Contrast k-Space Cold Diffusion (Integration plan idea 6).

Plan: TODO/integration_plan_ulf_cheap_fast_mri.md §6.

Cold-diffusion in the **frequency domain** that bridges contrasts
(e.g. T1 ↔ T2) without a lossy intermediate image representation.

Forward corruption schedule for ``α(t) ∈ [0, 1]``:

    ``k_t = (1 − α(t)) · k_src + α(t) · k_dst + σ(t) · ε``

with ``ε ~ CN(0, I)`` and a small noise ``σ(t)``.  The reverse step is
the standard cold-diffusion update

    ``k_{t-1} = k_t − D(k_t, t) + D̂(k_t, t)``

where ``D̂`` is the parameterised "destination predictor" — the
generator network in this strategy.

Wired components:

- :meth:`forward_corrupt`         — analytic corruption ``α(t)`` schedule.
- :meth:`reverse_step`            — single cold-diffusion reverse step.
- :meth:`_step_inputs`            — the interpolant fed to the predictor,
  graded by an L2 on the destination and on the residual ``k_t - k_src``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.cross_contrast_bridge_steps import (
    bridge_inputs,
    bridge_pair,
    bridge_prediction,
    bridge_terms,
)

from .diffusion import DiffusionTrainingStrategy, as_validation_prediction
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .mixins.reference_batch import reference_from_batch
from .mixins.utils import _callable_accepts_kwarg
from .target_role_fold import target_role_computer
from .validation_rng import fixed_validation_draws


def _flat_rows(x: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W, D)`` -> ``(B*D, C, H, W)`` volume-major, as ``reference_from_batch`` flattens."""
    if x.dim() != 5:
        return x
    b, c, h, w, d = x.shape
    return x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)


class CrossContrastKspaceDiffusionStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Cold-diffusion in k-space for cross-contrast translation."""

    reads_raw_batch_target = True

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="cross_contrast_kspace_diffusion")

    # parallel_compat: Calls the generator only through its wrapped forward and builds no parameters;
    # a permission is not inherited from the diffusion parent, so it is stated here.
    parallel_compat = frozenset({"replicated"})

    #: Loss ownership (issue #1918). mse_loss(dst_hat, k_dst) is a K-SPACE term and stays inline; declared
    #: ``losses.image_losses`` fold onto the image-domain destination, ifft2c(dst_hat) against ifft2c(k_dst).
    required_losses: ClassVar[Mapping[str, str]] = {
        "bridge_destination": "kspace_losses",
        "bridge_residual": "kspace_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"bridge_destination", "bridge_residual"})
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    sigma_max: float = 0.05
    _step_computer = target_role_computer

    @staticmethod
    def alpha_schedule(t: torch.Tensor) -> torch.Tensor:
        return t.clamp(0.0, 1.0)

    def forward_corrupt(
        self,
        k_src: torch.Tensor,
        k_dst: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a = self.alpha_schedule(t).view(-1, *([1] * (k_src.dim() - 1)))
        if eps is None:
            eps_re = torch.randn_like(k_src.real if torch.is_complex(k_src) else k_src)
            eps_im = torch.randn_like(k_src.real if torch.is_complex(k_src) else k_src)
            eps = torch.complex(eps_re, eps_im) if torch.is_complex(k_src) else eps_re
        sigma_t = self.sigma_max * (a * (1 - a)) * 4.0
        return (1 - a) * k_src + a * k_dst + sigma_t * eps

    @torch.no_grad()
    def reverse_step(
        self,
        k_t: torch.Tensor,
        t: torch.Tensor,
        predict_dst: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        dt: float = 0.05,
    ) -> torch.Tensor:
        a = self.alpha_schedule(t).view(-1, *([1] * (k_t.dim() - 1)))
        a_prev = (a - dt).clamp(0.0, 1.0)
        dst_hat = predict_dst(k_t, t)
        # Move along the schedule by one dt, replacing the destination component.
        return k_t + (a_prev - a) * (dst_hat - (k_t - (1 - a) * 0))

    def _generate_validation_prediction(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        *,
        start_timestep: int | None = None,
        with_second_repetition: bool = False,
        accel: float | None = None,
    ) -> torch.Tensor:
        """Walk the source->destination bridge the arm trained, from the source contrast."""
        for stash in (
            "_zf_measurement",
            "_rung_mask",
            "_rung_measured_maps",
            "_rung_gain_proposals",
            "_rung_guide_proposals",
            "_rung_input_fingerprint",
            "_ensemble_members",
            "_residual_rung",
            "_calibration_rung",
        ):
            setattr(self, stash, None)
        gen = self.env.generator
        image_domain = getattr(self.config.model, "model_domain", None) == "image"
        if image_domain:
            k_src = reference_from_batch(batch_data, target_batch.device, target_batch.shape[0])
        else:
            k_src = read_batch_field(batch_data, "kspace_source")
        if k_src is None:
            raise ValueError(
                "cross_contrast validation needs the source contrast "
                "(batch['kspace_source'], or the separate-layout reference); the batch has none."
            )
        contrast_idx = read_batch_field(batch_data, "contrast_idx")
        takes_contrast = _callable_accepts_kwarg(
            getattr(unwrap_model(gen), "forward", gen), "contrast_idx"
        )
        steps = self._resolve_validation_sampling_steps()
        n = 20 if steps is None else int(steps)
        x, dst_hat = k_src, None
        with fixed_validation_draws(k_src.device, kwargs.get("batch_idx")):
            for k in range(n):
                t = torch.full((x.shape[0],), k / n, device=x.device)
                dst_hat = gen(x, t, contrast_idx=contrast_idx) if takes_contrast else gen(x, t)
                a_next = self.alpha_schedule(t + 1.0 / n).view(-1, *([1] * (x.dim() - 1)))
                x = (1 - a_next) * k_src + a_next * dst_hat
        return as_validation_prediction(dst_hat, target_batch)

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        return step, bridge_terms(self, step)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        # F6 (round 6 2026-05-17): orchestrator-kwargs canonical signature.
        # F8b inheritance: read generator from self.env.generator
        # (the StrategyContext dataclass has no ``generator`` field).
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        gen = getattr(self.env, "generator", None)
        if gen is None:
            raise RuntimeError(
                "cross_contrast_kspace_diffusion strategy: env.generator is "
                "None — the DI container did not produce a generator. Check "
                "the ModelBuilder wiring."
            )
        model_cfg = getattr(getattr(self, "config", None), "model", None)
        image_domain = getattr(model_cfg, "model_domain", None) == "image"
        if image_domain:
            # model_domain: image bridges RSS magnitudes: the loader's rss_image combine
            # turns both the target and the separate-layout source into images.
            k_dst = read_batch_field(batch, "target")
            if k_dst is None or read_batch_field(batch, "kspace_source") is None:
                raise ValueError(
                    "cross_contrast_kspace_diffusion with model_domain: image requires "
                    "batch['target'] and batch['kspace_source'] (data.pairing.source_layout: "
                    "separate)."
                )
            k_dst = _flat_rows(k_dst)
            k_src = reference_from_batch(batch, k_dst.device, k_dst.shape[0])
            return bridge_inputs(self, gen, batch, k_src, k_dst, image_domain=True)

        # The cross-contrast bridge is DEFINED on a source/destination k-space
        # pair: `forward_corrupt` interpolates between them. Falling back to the
        # parent here trained a plain reconstruction objective under a
        # cross-contrast arm name and reported success (audit A5; pitfall #16) —
        # the run looked healthy and the mechanism the arm exists to test never
        # fired. Raise instead (pitfall #9).
        k_src = read_batch_field(batch, "kspace_source")
        k_dst = read_batch_field(batch, "kspace_target")
        if k_src is None or k_dst is None:
            # This used to fall through to the parent's plain reconstruction
            # objective, which is the facade shape (pitfall #16): the arm keeps
            # its cross-contrast name, smoke-passes, and trains a vanilla
            # denoiser. No dataset under src/spectramr/data/ emits either key, so
            # the fallthrough was not a rare edge case -- it was the only path.
            missing = [
                name
                for name, value in (("kspace_source", k_src), ("kspace_target", k_dst))
                if value is None
            ]
            raise ValueError(
                "cross_contrast_kspace_diffusion requires batch['kspace_source'] "
                f"and batch['kspace_target'] (paired per-contrast k-space); {missing!r} "
                "missing. The batch supplies "
                f"{sorted(batch) if isinstance(batch, dict) else type(batch).__name__!r}. "
                "No dataset currently produces these keys; a cross-contrast paired "
                "k-space loader must emit them before this strategy can run. Falling "
                "back to the plain reconstruction loss would train a vanilla denoiser "
                "under this arm's name."
            )
        return bridge_inputs(self, gen, batch, k_src, k_dst, image_domain=False)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return bridge_prediction(prepared)

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return bridge_pair(prepared, prediction)
