"""Field-degradation cold diffusion (MICCAI MRIxFields2026, B-2.4).

Cold diffusion (Bansal et al. 2022) replaces Gaussian noising with an arbitrary
*deterministic* degradation. Here the degradation is **field down-conversion**: a
progressive low-pass whose cutoff shrinks from ``max_cutoff`` (t=0, sharp high-field)
to ``min_cutoff`` (t=T, ULF resolution loss). A restorer ``R_phi(x_t, t)`` is trained
to map each degraded image back to the high-field target, and the image is recovered
by the improved cold-diffusion sampling rule

    x_hat_0 = R(x_t, t);  x_{t-1} = x_t - D_t(x_hat_0) + D_{t-1}(x_hat_0).

Lineage: the project's experiment_11 cold diffusion uses a k-space-undersampling
degradation; this is the same algorithm with a field-down-conversion operator,
built self-contained on the physics SSOT (``fft2c`` via ``_lowpass_otf``) rather
than the k-space-specific machinery. Pure helpers hold the testable math.
``degradation: gaussian`` swaps ``D_t`` for isotropic Gaussian noising (the b24 comparator).

SCOPE / LIMITATION: the training step trains the restorer to
invert a SYNTHETIC low-pass of the high-field **target** (it ignores ``batch['input']``).
At validation ``cold_diffusion_sample`` starts the reverse chain from the REAL ULF
``batch['input']``, which is not exactly a synthetic low-pass of the target (different
noise/contrast). Validation-on-real-ULF is thus a TRANSFER test of the restorer, and
the synthetic field-down-conversion is a surrogate for real ULF degradation — an
acknowledged approximation, not an implied exact train/val match.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.seed_lookup import stream_seed
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.field_cold_diffusion_gaussian import (
    _restore,
    gaussian_degrade,
    gaussian_diffusion_sample,
)

from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy
from .ulf_map_strategy import _lowpass_otf


def _cutoff_at(t: int, n_steps: int, min_cutoff: float, max_cutoff: float) -> float:
    """Low-pass cutoff at step ``t`` — GEOMETRIC (log-linear) from max at t=0 to min
    at t=n_steps.

    A Gaussian OTF is near-identity for large cutoff and collapses near the small end,
    so a *linear* cutoff schedule removes ~80% of the image-space degradation in the
    last 2 steps (a near-degenerate middle). Geometric interpolation gives roughly
    equal per-step spectral-energy increments, so the multi-step path is meaningful.
    """
    if n_steps <= 0:
        return max_cutoff
    frac = min(max(t / n_steps, 0.0), 1.0)
    return max_cutoff * (min_cutoff / max_cutoff) ** frac


def field_degrade(
    x: torch.Tensor, t: int, n_steps: int, min_cutoff: float, max_cutoff: float
) -> torch.Tensor:
    """Deterministic field down-conversion ``D_t``: progressive low-pass (real out).

    ``t=0`` is near-identity (cutoff=max_cutoff); ``t=n_steps`` is the ULF end
    (cutoff=min_cutoff). FFT round-trip via the physics SSOT.
    """
    if t <= 0:
        return x
    cutoff = _cutoff_at(t, n_steps, min_cutoff, max_cutoff)
    h_otf = _lowpass_otf(x.shape[-2], x.shape[-1], cutoff, x.device, torch.float32)
    return ifft2c(h_otf * fft2c(x)).real


def field_degrade_delta(
    x: torch.Tensor, t: int, n_steps: int, min_cutoff: float, max_cutoff: float
) -> torch.Tensor:
    """``D_{t-1}(x) - D_t(x)`` through one FFT pair (``D`` is linear: ``H_{t-1} - H_t``).

    ``D_0`` is the identity, so its OTF is 1; the two-call form needs two FFT pairs.
    """
    h, w = x.shape[-2], x.shape[-1]
    h_t = _lowpass_otf(h, w, _cutoff_at(t, n_steps, min_cutoff, max_cutoff), x.device, torch.float32)
    if t - 1 <= 0:
        h_diff = 1.0 - h_t
    else:
        cutoff_prev = _cutoff_at(t - 1, n_steps, min_cutoff, max_cutoff)
        h_diff = _lowpass_otf(h, w, cutoff_prev, x.device, torch.float32) - h_t
    return ifft2c(h_diff * fft2c(x)).real





@torch.no_grad()
def cold_diffusion_sample(
    restorer: Any,
    x_start: torch.Tensor,
    n_steps: int,
    min_cutoff: float,
    max_cutoff: float,
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Improved cold-diffusion sampling (Bansal Alg. 2) from the ULF image ``x_T``."""
    x = x_start
    for t in range(n_steps, 0, -1):
        t_norm = torch.full((x.shape[0],), t / n_steps, device=x.device, dtype=x.dtype)
        x0_hat = _restore(restorer, x, t_norm, contrast_id)
        x = x + field_degrade_delta(x0_hat, t, n_steps, min_cutoff, max_cutoff)
    return x








#: degradation -> (training degradation, sampler). Both share the restorer, curriculum and objective.
_DEGRADATION_PATHS: dict[str, tuple[Any, Any]] = {
    "field_lowpass": (field_degrade, cold_diffusion_sample),
    "gaussian": (gaussian_degrade, gaussian_diffusion_sample),
}


class FieldColdDiffusionStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a field-down-conversion cold-diffusion restorer (B-2.4)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_cold_diffusion", workflows=None
    )

    #: Loss ownership: the objective is the declared image losses on the restored image.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    folded_total_column: ClassVar[str | None] = "loss_restore"
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset({"image_losses"})

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "field_cold_diffusion", None)
        self._fcd_n_steps = int(getattr(cfg, "n_steps", 10)) if cfg is not None else 10
        self._fcd_train_steps = int(getattr(cfg, "train_steps", 10)) if cfg is not None else 10
        self._fcd_min = float(getattr(cfg, "min_cutoff", 0.25)) if cfg is not None else 0.25
        self._fcd_max = float(getattr(cfg, "max_cutoff", 5.0)) if cfg is not None else 5.0
        self._fcd_degradation = str(getattr(cfg, "degradation", "field_lowpass"))
        if self._fcd_degradation not in _DEGRADATION_PATHS:
            raise ValueError(
                f"field_cold_diffusion.degradation={self._fcd_degradation!r} is unknown; "
                f"expected one of {sorted(_DEGRADATION_PATHS)}."
            )
        if self._fcd_degradation == "gaussian":
            self._fcd_schedule = {
                "sigma_min": float(cfg.noise_sigma_min),
                "sigma_max": float(cfg.noise_sigma_max),
            }
            self._fcd_sample_extra = {
                "seed": stream_seed("sampler"),
                "train_steps": self._fcd_train_steps,
            }

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The target degraded to a step ``t ~ U{1..train_steps}``, one per batch.

        ``train_steps`` is the training curriculum's own length: a shorter sampler changes
        neither the degradations nor the times the restorer is trained at.
        """
        batch = mapping_batch(self, step)
        target = batch["target"]
        train_steps = getattr(self, "_fcd_train_steps", 10)
        degrade, _ = _DEGRADATION_PATHS[self._degradation()]
        t = int(torch.randint(1, train_steps + 1, (1,)))  # drawn on the host
        x_t = degrade(target, t, train_steps, **self._schedule_kwargs())
        t_norm = torch.full(
            (target.shape[0],), t / train_steps, device=target.device, dtype=target.dtype
        )
        return PreparedInputs(
            x_t,
            batch_context={"target": target, "t": t_norm, "contrast_id": batch.get("contrast_id")},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        context = prepared.batch_context
        return Prediction(
            _restore(
                self.env.generator, prepared.model_input, context["t"], context["contrast_id"]
            )
        )

    def _degradation(self) -> str:
        return getattr(self, "_fcd_degradation", "field_lowpass")

    def _schedule_kwargs(self) -> dict[str, float]:
        """The schedule of the declared degradation (cutoffs, or noise stds)."""
        schedule = getattr(self, "_fcd_schedule", None)
        if schedule is not None:
            return dict(schedule)
        return {
            "min_cutoff": getattr(self, "_fcd_min", 0.25),
            "max_cutoff": getattr(self, "_fcd_max", 5.0),
        }

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = cold-diffusion sampling from the ULF input (the restored
        high-field image scored by the image metrics)."""
        x0 = batch_context.get("input", input_batch)
        contrast_id = batch_context.get("contrast_id", kwargs.get("contrast_id"))
        _, sample_fn = _DEGRADATION_PATHS[self._degradation()]
        return sample_fn(
            self.env.generator,
            x0,
            n_steps=getattr(self, "_fcd_n_steps", 10),
            contrast_id=contrast_id,
            **self._schedule_kwargs(),
            **getattr(self, "_fcd_sample_extra", {}),
        )
