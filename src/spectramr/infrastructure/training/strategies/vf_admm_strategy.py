"""Marker-Anchored Virtual Fiducial Reconstruction Strategy.

Implements the Marker-Anchored Digital Twin Pipeline as a training strategy:
the generator acts as a learned proximal regulariser and a marker-prior
projection anchors the fiducial voxels in a single forward pass. This is a
proximal/prior-projection step, not a multi-iteration ADMM unroll (no data
consistency loop, no μ/ρ dual variables exist in this strategy).

Pipeline
--------
1. **Probe**: Digital Twin embeds marker + applies physics degradation
2. **Extract**: B0/B1/PSF estimated from marker observations
3. **Construct**: Build operator chain from extracted parameters
4. **Regularise**: Generator (learned proximal) + marker-prior projection
   anchoring the fiducial voxels

All simulator parameters come from ``config.physics.digital_twin`` (SSOT);
loss weights come from ``config.losses.reconstruction`` (SSOT).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, NamedTuple

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.coil_map_metric_context import (
    coil_map_metric_context,
    routes_coil_map_metric,
)
from spectramr.infrastructure.training.strategies.listed_loss_build import (
    build_listed_losses,
)
from spectramr.infrastructure.training.strategies.loss_folding import drop_inline
from spectramr.infrastructure.training.strategies.mixins.twin_held_out import TwinSeverityLevels
from spectramr.infrastructure.training.strategies.ood_acceleration_readout import (
    ood_acceleration_readout,
    ood_accelerations,
)
from spectramr.infrastructure.training.strategies.simulator_builder import (
    acquired_kwargs,
    build_simulator_from_config,
    crop_like_twin,
    post_twin_crop_kwargs,
    twin_image_target,
    undersampling_mask_kwargs,
)
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.infrastructure.training.utils.domain_inference import loss_inverts_kspace_target
from spectramr.infrastructure.training.utils.metric_views import MetricViews
from spectramr.models.blocks.vf_modules import NoiseVarianceEstimator
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.vf_losses import declared_vf_weight

logger = logging.getLogger(__name__)


class _Reconstruction(NamedTuple):
    """One degrade-and-reconstruct pass, as the loss and the validation score read it."""

    pred: torch.Tensor
    clean_norm: torch.Tensor
    target_complex: torch.Tensor
    corrupted_input: torch.Tensor
    marker_prior: torch.Tensor
    marker_prior_rs: torch.Tensor


class ConcreteVFADMMStrategy(TwinSeverityLevels, BaseTrainingStrategy):
    """Single-pass reconstruction with marker-anchored prior projection.

    Per training step the loss path runs:
    - Step 1: Neural regularisation (generator as learned proximal map)
    - Step 2: Prior projection P(z) anchors marker voxels

    There is no data-consistency loop or multi-iteration ADMM unroll here;
    the marker prior is enforced via projection plus the marker/prior losses.

    Attributes:
        simulator: Digital Twin forward physics model (config-driven).
        noise_estimator: Marker-based noise variance estimator (monitoring).
    """

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"marker_prior", "marker_corruption"})
    #: Loss ownership: image_losses reach the objective through the reconstruction loss
    #: computer, except the marker term, which this strategy weighs inline.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"marker_corruption"})
    folds_image_losses: ClassVar[bool | None] = True
    fixed_loss_kwargs: ClassVar[dict[str, dict[str, Any]]] = {"marker_prior": {"lambda_prior": 1.0}}
    validation_skips_input_preparation = (
        "validation corrupts the loaded target through the twin, as training does; "
        "the loaded input never reaches the model"
    )

    capabilities = StrategyCapabilities(
        paradigm="vf_admm",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It simulates its model input from the target with its digital twin (markers, "
        "B0, motion, sampling), so a file handed to infer is not an input it was "
        "trained or validated on."
    )

    @classmethod
    def routes_context_metric(cls, name: str) -> bool:
        """Validation hands coil maps and the twin's rate to the coil-map metrics only."""
        return routes_coil_map_metric(name)

    @classmethod
    def converts_loader_target(cls, config: object) -> bool:
        """The loss inverse-transforms a raw k-space target itself."""
        return loss_inverts_kspace_target(config)

    synthesises_model_input: ClassVar[bool] = True

    #: The twin undersamples at ``physics.digital_twin.acceleration`` when its
    #: ``enable_undersampling`` is true; the top-level ``undersampling:`` block
    #: reaches nothing here (the k-space mixin's generator is never called), so
    #: this strategy does NOT claim ``applies_undersampling`` (VF review
    #: 2026-09-03). ``physics.digital_twin.ood_acceleration_range`` is read by
    #: ``validation_step`` (``ood_acceleration_readout``).
    reads_ood_acceleration_range = True

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    def _setup_strategy_specific_components(self) -> None:
        """Initialize Digital Twin from config, operator chain, and losses."""
        # ── Build simulator from config.physics.digital_twin (SSOT) ──
        self.simulator = build_simulator_from_config(self.config, self.device)

        # ── Setup Unified Reconstruction Loss Computer (V6.0 Compliance) ──
        from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
            UnifiedReconstructionLossComputer,
        )

        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config,
            device=self.device,
        )

        # ── Loss weights from config (SSOT) ──
        recon = self.config.losses.reconstruction
        self._lambda_prior = declared_vf_weight(recon, "prior")
        self._lambda_marker = declared_vf_weight(recon, "marker")

        # ── VF-specific losses (SSOT via registry; weights come from config) ──
        built = build_listed_losses(
            self.config.losses,
            ("marker_prior", "marker_corruption"),
            self.device,
            self.fixed_loss_kwargs,
        )
        self.loss_marker_prior, self.loss_marker = built["marker_prior"], built["marker_corruption"]

        # Noise variance estimator
        self.noise_estimator = NoiseVarianceEstimator()

        logger.info(
            "[VF-ADMM] λ_marker=%.2f, λ_prior=%.2f",
            self._lambda_marker,
            self._lambda_prior,
        )

    @staticmethod
    def _normalize_to_range(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize complex tensor magnitude for [-1, 1] bounded variation."""
        if not tensor.is_complex():
            # Fallback for real tensors
            t_min = tensor.min()
            t_max = tensor.max()
            t_range = t_max - t_min + 1e-8
            return 2.0 * (tensor - t_min) / t_range - 1.0, t_min, t_max

        # For native complex tensors, divide by the max magnitude
        t_max_mag = tensor.abs().max().clamp(min=1e-8)
        zero = torch.zeros(1, device=tensor.device)
        return tensor / t_max_mag, zero, t_max_mag

    #: Every built entry goes to the loss computer as ``losses_dict``, whatever its list.
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset({"image_losses", "kspace_losses", "complex_losses", "latent_losses"})

    def _reconstruct(self, target_complex: torch.Tensor, batch: Any = None) -> _Reconstruction:
        """Degrade ``target_complex`` with the twin as it is set now, normalise, run the network."""
        corrupted_image, marker_prior, _joint = self.simulator(
            target_complex,
            **acquired_kwargs(batch, target_complex),
            **post_twin_crop_kwargs(self),
        )
        target_complex = crop_like_twin(self.simulator, target_complex)

        clean_norm, t_min, t_max = self._normalize_to_range(target_complex)
        if target_complex.is_complex():
            corrupted_norm = corrupted_image / t_max
            marker_prior_norm = marker_prior / t_max
        else:
            corrupted_norm = 2.0 * (corrupted_image - t_min) / (t_max - t_min + 1e-8) - 1.0
            marker_prior_norm = marker_prior

        marker_prior_rs = (
            torch.cat([marker_prior_norm.real, marker_prior_norm.imag], dim=1)
            if torch.is_complex(marker_prior_norm)
            else marker_prior_norm
        )
        corrupted_input = torch.cat([corrupted_norm.real, corrupted_norm.imag], dim=1)
        # When the twin undersampled this batch, hand the sampling mask to the
        # generator so its data-consistency cascades enforce consistency
        # against the measured k-space (no-op kwarg for non-undersampling arms).
        pred = self.generator_model(
            corrupted_input,
            marker_prior=marker_prior_rs,
            **undersampling_mask_kwargs(self.simulator),
        )
        return _Reconstruction(
            pred, clean_norm, target_complex, corrupted_input, marker_prior_norm, marker_prior_rs
        )

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute ADMM-based reconstruction losses.

        Args:
            input_batch: Unused (we corrupt target internally).
            target_batch: Clean ground truth [B, C, H, W].
            epoch: Current epoch.

        Returns:
            Loss dict with 'g_total_loss' and components.
        """
        # ``validation_step`` hands over the pass it also scores.
        rec = kwargs.get("reconstruction") or self._reconstruct(
            twin_image_target(self.config, target_batch), kwargs.get("batch")
        )
        pred, clean_norm, marker_prior_norm = rec.pred, rec.clean_norm, rec.marker_prior
        clean_target = torch.cat([clean_norm.real, clean_norm.imag], dim=1)

        # Prior projection for this batch
        marker_mask = self.simulator.marker_mask.to(self.device)
        proj_mask = marker_mask
        if rec.marker_prior_rs.shape[1] != proj_mask.shape[1]:
            proj_mask = proj_mask.expand_as(rec.marker_prior_rs)
        prior_proj = MarkerPriorProjection(
            marker_mask=proj_mask,
            marker_prior=rec.marker_prior_rs,
        ).to(self.device)

        # Apply prior projection (anchor marker voxels)
        pred_anchored = prior_proj(pred)

        # Compute standard reconstruction losses
        env_losses: dict[str, Any] = {}
        if self.env and hasattr(self.env, "losses"):
            env_losses = drop_inline(self.env.losses or {}, type(self))

        # Live iteration (loop_state seam). Frozen at 0 the warm-up gate never
        # opened, so ``l1`` — undeclared by these arms and resolved from the
        # ``lambda_l1`` schema default of 10.0 — was absent from ``components``
        # for the whole run (pitfall #16, #1937).
        loss_output = self.loss_computer.compute(
            pred=pred_anchored,
            target=clean_target,
            epoch=epoch,
            iteration=resolve_loop_iteration(self),
            losses_dict=env_losses,
        )

        standard_recon_loss = loss_output.total
        if standard_recon_loss is None:
            standard_recon_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

        loss_prior = self.loss_marker_prior(
            pred,
            clean_target,
            marker_mask=marker_mask,
            marker_prior=marker_prior_norm,
        )
        loss_marker = self.loss_marker(
            pred,
            clean_target,
            marker_mask=marker_mask,
            ideal_marker=marker_prior_norm,
        )

        # Noise variance from marker (monitoring)
        noise_var = self.noise_estimator(rec.corrupted_input, marker_mask)

        g_total_loss = (
            standard_recon_loss
            + self._live_or_static_weight("prior", self._lambda_prior) * loss_prior
            + self._live_or_static_weight("marker_corruption", self._lambda_marker) * loss_marker
        )

        # Ensure loss is real before backward
        if torch.is_complex(g_total_loss):
            g_total_loss = g_total_loss.real

        result = {
            "g_total_loss": g_total_loss,
            "loss_prior": loss_prior.detach(),
            "loss_marker": loss_marker.detach(),
            "noise_var": noise_var.mean().detach(),
        }
        step = resolve_loop_iteration(self)
        # validation_step reuses this impl in eval mode; #183 scores training steps only,
        # on the magnitude pair ``_score`` scores, with the complex pair
        # kept for the phase metrics.
        if self.generator_model.training and self._training_metrics_due(self.config, step):
            pred_ri = pred.detach()
            pred_c, clean = _block_complex(pred_ri), clean_norm.detach()
            result.update(
                self._score_training_views(
                    MetricViews(
                        pred_c.abs(),
                        clean.abs(),
                        pred_c,
                        clean if torch.is_complex(clean) else None,
                    )
                )
            )
        for k, v in loss_output.components.items():
            result[k] = v.detach() if hasattr(v, "detach") else v

        return result

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate with deterministic degradation and image quality metrics."""
        batch_idx = kwargs.get("batch_idx", 0)
        target = self._validation_chained_target(target_batch)

        if target.ndim == 5:
            mid = target.shape[-1] // 2
            target = target[..., mid]

        with torch.no_grad(), fixed_validation_draws(self.device, batch_idx):
            # #1190: calling ``_compute_losses_impl`` directly bypasses the
            # ``_compute_losses`` wrapper that emits the ``model_output``
            # snapshot, so arm it here. ``snapshot_source("val")`` is the OUTER
            # manager so the phase is still "val" when the emit runs on exit --
            # without it the record would claim the training data chain.
            with (
                self.snapshot_source("val"),
                self._capture_model_output(
                    module=self.generator_model,
                    input_batch=target,
                    target_batch=target,
                    step=batch_idx,
                    batch=batch_data,
                ),
            ):
                rec = self._reconstruct(twin_image_target(self.config, target), batch_data)
                losses = self._compute_losses_impl(
                    target, target, epoch=0, batch=batch_data, reconstruction=rec
                )
            scores = self._score(rec, cache_visuals=True)

        result = {k: float(v) for k, v in losses.items() if isinstance(v, torch.Tensor)}
        result.update(scores)

        # Out-of-distribution rungs (physics.digital_twin.ood_acceleration_range):
        # the same corrupt-reconstruct-score pass with the twin held at each rung;
        # ``val_ood_accelerations`` is written on every step (0 when undeclared).
        with torch.no_grad(), fixed_validation_draws(self.device, batch_idx):
            result.update(
                ood_acceleration_readout(
                    self.simulator,
                    ood_accelerations(self.config),
                    lambda: self._score_at_current_twin(rec.target_complex, batch=batch_data),
                )
            )
        return result

    def _score_at_current_twin(
        self, target_complex: torch.Tensor, *, batch: Any = None
    ) -> dict[str, float]:
        """Reconstruct at the twin's current setting and score: one pass per OOD rung."""
        return self._score(self._reconstruct(target_complex, batch))

    def _score(
        self, rec: _Reconstruction, *, cache_visuals: bool = False
    ) -> dict[str, float]:
        """``val_psnr`` plus the configured validation metrics of one reconstruction.

        ``cache_visuals`` stores the magnitude pair for the pipeline's image capture
        (the in-distribution pass only).
        """
        clean_norm = rec.clean_norm
        # ADMM outputs real-stacked
        pred_c = _block_complex(rec.pred)
        pred_mag = pred_c.abs()
        target_mag = clean_norm.abs()
        pm = pred_mag.unsqueeze(1) if pred_mag.ndim == 3 else pred_mag
        tm = target_mag.unsqueeze(1) if target_mag.ndim == 3 else target_mag

        if cache_visuals:
            # Cache magnitude images for pipeline image capture (train.py:1561).
            # Without this, the pipeline feeds raw k-space through the generator
            # (which expects Digital Twin-processed input) and produces garbage.
            self._last_visual_pred = pm
            self._last_visual_target = tm

        mse = torch.nn.functional.mse_loss(pred_mag, target_mag)
        data_range = target_mag.max() - target_mag.min() + 1e-8
        psnr = 10.0 * torch.log10(data_range**2 / (mse + 1e-10))
        scores: dict[str, float] = {"val_psnr": float(psnr)}

        # Emit YAML-configured ``validation.metrics`` so early-stopping /
        # best-metric monitors (val_hfen, val_robust_mri_psnr, ...) resolve;
        # without this only val_psnr existed and monitors never fired
        # (dispatch 6944227, 2026-05-25). compute() guards each metric, so a
        # single failure is skipped, not fatal -- surfaced as a warning, never
        # silently swallowed (CLAUDE.md #9/#10).
        computer = getattr(self, "validation_metrics_computer", None)
        if computer is not None:
            # Outside the ``try``: an unmeasurable g-factor is a config defect, not a skipped metric.
            context = coil_map_metric_context(
                computer, self.config, rec.target_complex, float(self.simulator.acceleration)
            )
            extra = {} if context is None else {"context": context}
            # The complex pair feeds the phase metrics (kspace_error, phase_mse). A failing computer
            # raises: swallowing it left val_psnr alone and a monitor on another metric failed later.
            target_c = clean_norm if torch.is_complex(clean_norm) else None
            views = MetricViews(pm, tm, pred_c, target_c)
            scores.update({k: float(v) for k, v in views.compute(computer, **extra).items()})
        return scores


def _block_complex(pred: torch.Tensor) -> torch.Tensor:
    """Complex image from the generator's ``[re..., im...]`` block layout (as trained against)."""
    half = pred.shape[1] // 2
    return torch.complex(pred[:, :half], pred[:, half:])


__all__ = ["ConcreteVFADMMStrategy"]
