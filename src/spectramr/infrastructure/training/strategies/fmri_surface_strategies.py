"""fMRI surface / connectivity / HRF strategies — §§3, 4, 5.

* :class:`CorticalConformalFMRIReconStrategy`
  (``cortical_conformal_fmri_recon``) — fMRI §3. Reconstructs BOLD in
  conformally-flattened cortical coordinates. Pre-computed flattening
  grid is supplied via the batch; absent it, the strategy degenerates
  to a vanilla L1 reconstruction with a Laplacian-difference regulariser.
* :class:`RiemannianDFCDiffusionStrategy`
  (``riemannian_dfc_diffusion``) — fMRI §4. Riemannian DSM on the SPD
  manifold of FC matrices. Score is provided by ``tangent_spd_diffusion``.
* :class:`HRFManifoldDiffusionStrategy`
  (``hrf_manifold_diffusion``) — fMRI §5. 1-D denoising-score-matching
  diffusion on HRF time courses. (A Beltrami time-reparameterisation
  anchor term was removed: it was driven by a constant-zero input and so
  was identically zero with no gradient — see the audit 2026-06 note.)

References:
    [14] Gu et al., "Genus zero surface conformal mapping",
         *IEEE Trans. Med. Imag.*, 23(8), 2004.
    [18] Pennec et al., *Int. J. Comput. Vis.*, 66(1), 2006.
    [26] Friston et al., "Nonlinear responses in fMRI: Balloon model",
         *NeuroImage*, 12(4), 2000.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.manifolds.spd_manifold import (
    SPDManifold,
)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.cortical_flatten import flatten_pair_to_disk
from spectramr.infrastructure.training.strategies.fmri_surface_steps import (
    conformal_curvature,
    flattened_inputs,
    noised_hrf,
    noised_spd,
)
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_loss_weights,
)
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term, graded_loss
from .listed_loss_build import pair_term

logger = logging.getLogger(__name__)


class CorticalConformalFMRIReconStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Surface-based BOLD reconstruction in conformal cortical coordinates."""

    capabilities = StrategyCapabilities(
        paradigm="cortical_conformal_fmri_recon",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    #: The L1 fidelity is inline; every other declared image loss folds onto (recon, target).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        self._declared_weights = declared_loss_weights(self.config)
        weight = self._declared_weights.get("l1")
        if weight is None:
            raise ValueError(
                f"{type(self).__name__} computes an inline L1 term whose weight lives on "
                "losses.image_losses: declare `- {name: l1, weight: <w>}`."
            )
        self.lambda_l1 = float(weight)
        # Typed sub-block (pitfall #15); the mount coerces a YAML mapping to the
        # validated block, so this is now a real typed read (was a silent
        # getattr-against-dict default).
        cfg = getattr(self.config.training, "cortical_conformal_fmri_recon", None)
        self.lambda_curv = float(cfg.lambda_curvature) if cfg is not None else 0.1
        logger.info(
            "CorticalConformalFMRIReconStrategy (source=%s): lambda_curvature=%.4g",
            "config" if cfg is not None else "defaults",
            self.lambda_curv,
        )

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Grade in the flattened coordinates training reconstructs in."""
        x_disk, y_disk = flatten_pair_to_disk(
            input_batch.to(self.device, non_blocking=True),
            target_batch.to(self.device, non_blocking=True),
            read_batch_field(batch_data, "cortex_flatten_grid"),
            type(self).__name__,
        )
        return super().validation_step(x_disk, y_disk, **kwargs)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return flattened_inputs(step, type(self).__name__)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            Term("cortical_fmri_recon", graded_loss("l1"), "l1"),
            Term("cortical_fmri_conformal_curvature", conformal_curvature, self.lambda_curv),
        )


class RiemannianDFCDiffusionStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Riemannian DSM on Sym⁺(n) for dynamic-FC generation.

    Caller supplies a batch of clean FC matrices via ``input_batch``
    (shape ``[B, n, n]`` SPD). The forward noise perturbation is
    performed in the affine-invariant exp map; the loss is the
    Frobenius residual between the predicted tangent score and the
    chart-space target tangent.
    """

    capabilities = StrategyCapabilities(
        paradigm="riemannian_dfc_diffusion",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator is a score network over connectivity matrices and no sampler is "
        "defined."
    )

    required_losses: ClassVar[Mapping[str, str]] = {
        "score_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"score_matching"})
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        cfg = getattr(self.config.training, "riemannian_dfc_diffusion", None)
        self.sigma_min = float(cfg.sigma_min) if cfg is not None else 1e-2
        self.sigma_max = float(cfg.sigma_max) if cfg is not None else 1.0
        logger.info(
            "RiemannianDFCDiffusionStrategy (source=%s): sigma_min=%.4g, sigma_max=%.4g",
            "config" if cfg is not None else "defaults",
            self.sigma_min,
            self.sigma_max,
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return noised_spd(self, step.input_batch)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        sigma = prepared.batch_context["sigma"]
        return Prediction(self.generator_model(prepared.model_input, sigma))

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (pair_term(self, "riemannian_dfc_dsm", "score_matching"),)

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        """One-step denoise of a fixed-noise SPD matrix with the trained score, scored vs clean."""
        del kwargs
        clean, _ = self._validation_chained_pair(
            validation_prepared_input(self, input_batch.to(self.device, non_blocking=True)),
            target_batch.to(self.device, non_blocking=True),
        )
        sigma = clean.new_full((clean.shape[0],), (self.sigma_min * self.sigma_max) ** 0.5)
        gen = torch.Generator(device=clean.device).manual_seed(0)
        noise = torch.randn(clean.shape, generator=gen, device=clean.device, dtype=clean.dtype)
        noise = 0.5 * (noise + noise.transpose(-1, -2)) * sigma.view(-1, 1, 1)
        manifold = SPDManifold(n=clean.shape[-1])
        noisy = manifold.exp_map(clean, noise)
        self.generator_model.eval()
        score = self.generator_model(noisy, sigma)
        self.generator_model.train()
        denoised = manifold.exp_map(noisy, sigma.view(-1, 1, 1) * score)
        computer = self._get_validation_metrics_computer(self.config)
        metrics = {f"val_{k}": v for k, v in computer.compute(denoised, clean).items()}
        target_score = -noise / sigma.view(-1, 1, 1).clamp_min(1e-6)
        metrics["val_riemannian_dfc_dsm"] = shared_loss("l2")(score, target_score)
        return metrics


class HRFManifoldDiffusionStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """1-D diffusion over the HRF function manifold."""

    validation_skips_input_preparation = (
        "validation noises a fixed clean HRF; the loaded input is unused"
    )

    capabilities = StrategyCapabilities(
        paradigm="hrf_manifold_diffusion",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator is a score network over haemodynamic responses and no sampler is defined."
    )

    required_losses: ClassVar[Mapping[str, str]] = {
        "score_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"score_matching"})
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        cfg = getattr(self.config.training, "hrf_manifold_diffusion", None)
        self.sigma_min = float(cfg.sigma_min) if cfg is not None else 1e-2
        self.sigma_max = float(cfg.sigma_max) if cfg is not None else 1.0
        logger.info(
            "HRFManifoldDiffusionStrategy (source=%s): sigma_min=%.4g, sigma_max=%.4g",
            "config" if cfg is not None else "defaults",
            self.sigma_min,
            self.sigma_max,
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return noised_hrf(self, step.input_batch, step.target_batch)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        score = self.generator_model(prepared.model_input, prepared.batch_context["sigma"])
        return Prediction(score.squeeze(1) if score.dim() == 3 else score)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (pair_term(self, "hrf_diffusion_dsm", "score_matching"),)

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        """One-step denoise of a fixed-noise HRF with the trained score (called with sigma)."""
        del kwargs, input_batch
        clean = self._validation_chained_target(target_batch.to(self.device, non_blocking=True))
        sigma = clean.new_full((clean.shape[0],), (self.sigma_min * self.sigma_max) ** 0.5)
        gen = torch.Generator(device=clean.device).manual_seed(0)
        noise = torch.randn(clean.shape, generator=gen, device=clean.device, dtype=clean.dtype)
        noisy = clean + sigma.view(-1, 1) * noise
        self.generator_model.eval()
        score = self.generator_model(noisy, sigma)
        self.generator_model.train()
        if score.dim() == 3:
            score = score.squeeze(1)
        # Unlike the SPD arm, training regresses the true score -noise / sigma of unit noise,
        # so Tweedie's step is sigma**2.
        denoised = noisy + sigma.view(-1, 1).square() * score
        computer = self._get_validation_metrics_computer(self.config)
        metrics = {f"val_{k}": v for k, v in computer.compute(denoised, clean).items()}
        target_score = -noise / sigma.view(-1, 1).clamp_min(1e-6)
        metrics["val_hrf_diffusion_dsm"] = shared_loss("l2")(
            score, target_score
        )
        return metrics


__all__ = [
    "CorticalConformalFMRIReconStrategy",
    "HRFManifoldDiffusionStrategy",
    "RiemannianDFCDiffusionStrategy",
]
