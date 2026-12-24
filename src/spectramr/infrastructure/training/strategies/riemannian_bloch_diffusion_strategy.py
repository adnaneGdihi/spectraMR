"""Riemannian Bloch diffusion — Idea 5.

Forward (noising) SDE on the manifold M = {(M0, T1, T2)}, reverse SDE
using the learned tangent-space score. Training objective is the
Riemannian denoising score-matching loss with Varadhan's small-time
heat-kernel approximation for the conditional score:

    ∇_{θ_t} log p_{t|0}(θ_t | θ_0) ≈ −d_g(θ_t, θ_0)² / (4t).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.infrastructure.physics.manifolds import BlochRelaxationManifold
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.riemannian_bloch_heldout import (
    HeldoutProtocol,
    forward_draw,
    heldout_prediction,
)
from spectramr.infrastructure.training.strategies.rng_streams import validation_generator
from spectramr.models.capabilities import StrategyCapabilities

logger = logging.getLogger(__name__)

#: Points per step above which the exact Fisher metric is refused in favour of the cached grid.
_UNCACHED_POINT_LIMIT = 4096


class RiemannianBlochDiffusionStrategy(BaseTrainingStrategy):
    """Diffusion on the Bloch relaxation manifold.

    Debug-snapshot contract (CLAUDE.md non-negotiable 14): the model is fed
    ``theta_t``, a tangent-perturbed point on the manifold, not the prepared
    input, so the class declares it and emits the real input under
    ``diffusion_step`` (cohort review 2026-09-02, T0.8).
    """

    validation_skips_input_preparation = (
        "unconditional model: validation noises the held-out target maps"
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator is a score network on the Bloch manifold; validation is a held- "
        "out denoising probe, not a reconstruction."
    )

    #: Written by :meth:`validation_step`, which grades the held-out pass itself.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="riemannian_bloch_diffusion",
        emitted_metrics=frozenset({"val_geodesic_qmap_error", "val_geodesic_qmap_error_noised"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: The objective is the Fisher-metric tangent-score residual, which no registered loss
    #: computes; no declared loss is inline and none is folded.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        rbd = getattr(self.config.training, "riemannian_bloch_diffusion", None)
        self.t_min = float(getattr(rbd, "t_min", 1e-3)) if rbd else 1e-3
        self.t_max = float(getattr(rbd, "t_max", 1.0)) if rbd else 1.0
        self.step_size_init = float(getattr(rbd, "step_size_init", 0.05)) if rbd else 0.05
        self.injectivity_safety_factor = (
            float(getattr(rbd, "injectivity_safety_factor", 0.5)) if rbd else 0.5
        )
        cache_res = int(getattr(rbd, "metric_cache_resolution", 0)) if rbd else 0
        self.metric_refresh_interval = (
            int(getattr(rbd, "metric_refresh_interval", 50)) if rbd else 50
        )
        use_ckpt = bool(getattr(rbd, "enable_bloch_checkpoint", False)) if rbd else False
        self.manifold = BlochRelaxationManifold(
            cache_resolution=cache_res,
            use_bloch_checkpoint=use_ckpt,
        )
        self._last_refresh_epoch = -1
        self._logged_point_count = -1
        self._heldout = HeldoutProtocol.from_knobs(
            getattr(rbd, "heldout_eval_t", None) if rbd else None,
            t_min=self.t_min,
            t_max=self.t_max,
            step_size=self.step_size_init,
        )
        if self._heldout is not None:
            logger.info("[RIEMANNIAN-BLOCH] held-out q-map pass: %s", self._heldout.describe())
        self._qmap_metric: Any = None

    def _to_manifold_points(self, target_batch: torch.Tensor) -> torch.Tensor:
        """Reduce the target to ``[N, 3]`` points on M = {(M0, T1, T2)}.

        ``[B, 3]`` is already a stack of manifold points. A parameter-map stack
        ``[B, 3, *spatial]`` -- what ``dataset_type: quantitative`` serves --
        carries one manifold point per voxel, and the parameter axis is the
        CHANNEL axis.

        The previous reduction was ``flatten(start_dim=1)[..., :3]``, which on a
        map stack returns the first three voxels of the FIRST map and reads them
        as (M0, T1, T2). That is finite, plausible and wrong: the DSM residual
        falls smoothly while the model fits three T1 pixels. It never fired
        before because ``QuantitativeMapDataset`` emitted no ``target`` at all,
        so no batch ever reached this strategy.
        """
        dim = self.manifold.dim
        if target_batch.dim() < 2:
            raise ValueError(
                f"RiemannianBlochDiffusionStrategy expects a target of at least "
                f"2 dims; got shape {tuple(target_batch.shape)}."
            )
        if target_batch.dim() == 2:
            if target_batch.shape[-1] != dim:
                raise ValueError(
                    f"RiemannianBlochDiffusionStrategy expects [B, {dim}] "
                    f"manifold points (M0, T1, T2); got "
                    f"{tuple(target_batch.shape)}."
                )
            return target_batch
        if target_batch.shape[1] != dim:
            raise ValueError(
                f"RiemannianBlochDiffusionStrategy expects the parameter axis "
                f"on dim 1 with exactly {dim} channels (M0, T1, T2); got "
                f"{tuple(target_batch.shape)}. With dataset_type=quantitative "
                f"that means quantitative.target_maps must declare exactly "
                f"{dim} maps, in (M0/PD, T1, T2) order."
            )
        points = target_batch.movedim(1, -1).reshape(-1, dim)
        n_points = points.shape[0]
        if self.manifold.cache_resolution <= 0 and n_points > _UNCACHED_POINT_LIMIT:
            raise ValueError(
                f"{n_points} manifold points per step with the Fisher-metric "
                f"cache disabled; the exact metric is limited to "
                f"{_UNCACHED_POINT_LIMIT} points per step. Set training.riemannian_bloch_diffusion."
                f"metric_cache_resolution (32 is the corpus value) to use the "
                f"interpolated grid, or reduce data.batch_size / patch_size."
            )
        if self._logged_point_count != n_points:
            logger.info(
                "[RIEMANNIAN-BLOCH] target %s -> %d manifold points/step "
                "(one per voxel, parameter axis = channels)",
                tuple(target_batch.shape),
                n_points,
            )
            self._log_coordinate_ranges(points)
            self._logged_point_count = n_points
        return points

    def _log_coordinate_ranges(self, points: torch.Tensor) -> None:
        """Report each coordinate's median against the manifold's own bounds.

        ``_interpolate_metric_cache`` normalises to the grid and then
        ``clamp``s, so a coordinate that is systematically outside
        ``cache_bounds`` -- a wrong channel order, or M0 in arbitrary rather
        than unit scale -- pins every point to the grid edge and returns a
        corner metric. That is silent and the loss stays plausible. We cannot
        decide from here whether a given corpus is mis-scaled or merely
        wide-ranging, so the measured fact is logged rather than guessed at.

        The ``.median()``/``.item()`` calls here are GPU syncs, so this runs
        once per distinct target shape (guarded by ``_logged_point_count``),
        not per step -- it is startup reporting, not steady-state work.
        """
        names = ("M0", "T1", "T2")
        for d, (lo, hi) in enumerate(self.manifold.cache_bounds):
            axis = points[:, d]
            outside = ((axis < lo) | (axis > hi)).float().mean().item()
            logger.info(
                "[RIEMANNIAN-BLOCH]   %s: median=%.4g range=[%.4g, %.4g] "
                "declared bounds=[%.4g, %.4g] outside=%.1f%%",
                names[d],
                axis.median().item(),
                axis.min().item(),
                axis.max().item(),
                lo,
                hi,
                100.0 * outside,
            )

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        # Refresh the metric cache at the configured interval. The first
        # call always rebuilds so the cache is consistent with any
        # pulse-sequence parameters that may have changed since the
        # constructor.
        if self.metric_refresh_interval > 0 and (
            self._last_refresh_epoch < 0
            or epoch - self._last_refresh_epoch >= self.metric_refresh_interval
        ):
            self.manifold.refresh_metric_cache()
            self._last_refresh_epoch = epoch
        # The target carries the clean manifold points. ``input`` is unused:
        # this is unconditional score matching on p(M0, T1, T2), so the arm
        # legitimately declares ``quantitative.input_source: maps``.
        del input_batch
        theta0 = self._to_manifold_points(target_batch)
        b = theta0.shape[0]
        device = theta0.device
        t = torch.rand(b, device=device) * (self.t_max - self.t_min) + self.t_min
        theta_t = forward_draw(self.manifold, theta0, t.unsqueeze(-1), torch.randn_like(theta0))
        # Heat-kernel approximation: ∇_θ_t log p_{t|0} ≈ -log_map(θ_t, θ_0) / t.
        target_tangent = -self.manifold.log_map(theta_t, theta0) / t.unsqueeze(-1)
        self._declare_model_input({"theta_t": theta_t, "t": t}, extra={"model_input_key": "theta_t"})
        predicted_tangent = self.generator_model(theta_t, t, None)
        # Inner product is in the Fisher metric; we use a per-point linearisation.
        G = self.manifold.metric_tensor(theta_t)  # [B, 3, 3]
        diff = (predicted_tangent - target_tangent).unsqueeze(-1)  # [B, 3, 1]
        quad = (diff.transpose(-1, -2) @ G @ diff).squeeze(-1).squeeze(-1)
        loss = quad.mean()
        return {
            "g_total_loss": loss,
            "rdsm_quadratic_residual": loss.detach(),
            "rdsm_mean_t": t.mean().detach(),
        }

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, float]:
        """Noise each held-out map, denoise it with the learned field, grade both.

        ``val_geodesic_qmap_error`` scores the denoised map and
        ``val_geodesic_qmap_error_noised`` the denoiser's input, so a field that
        does not beat its own input is visible. Both are means over foreground
        voxels only (M0, T1, T2 all > 0). The noise draw is seeded from
        ``run.seed`` and the batch index, so every pass scores the same draws.
        """
        del input_batch  # unconditional model: the held-out target is theta_0
        if self._heldout is None:
            raise ValueError(
                "validation is enabled but training.riemannian_bloch_diffusion."
                "heldout_eval_t is unset: the held-out q-map pass needs a declared "
                "noise level."
            )
        if self._qmap_metric is None:
            # The strategy's cached manifold: graded in the geometry trained in.
            self._qmap_metric = MetricsRegistry.get("geodesic_qmap_error", manifold=self.manifold)
        maps = target_batch.to(self.device, non_blocking=True)
        self._to_manifold_points(maps)  # shape contract + uncached-metric guard
        gen = validation_generator("riemannian_bloch", int(kwargs.get("batch_idx", 0)), maps.device)
        model = self.generator_model
        was_training = model.training
        model.eval()
        try:
            pred, noised, fg = heldout_prediction(
                self.manifold, lambda th, t: model(th, t, None), maps, self._heldout, gen
            )
        finally:
            model.train(was_training)
        self._last_visual_pred = pred.detach()
        self._last_visual_target = maps.detach()
        return {
            "val_geodesic_qmap_error": self._qmap_metric(pred, maps, foreground=fg),
            "val_geodesic_qmap_error_noised": self._qmap_metric(noised, maps, foreground=fg),
        }


__all__ = ["RiemannianBlochDiffusionStrategy"]
