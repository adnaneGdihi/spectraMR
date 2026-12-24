"""Stage 4 of the validation metric pass: image-metric inputs."""

import logging

import torch

from spectramr.config.schemas.coil_basis_rules import sense_adjoint_scored
from spectramr.core.curriculum import SHORT_RUN_BYPASS_ITERATIONS
from spectramr.core.metrics.scalar_transfer import fuse_to_host
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.mixins.test_kspace_feed import rung_tag
from spectramr.infrastructure.training.utils.coil_reference import reference_views
from spectramr.infrastructure.training.utils.metric_transform import resolve_metric_transform


def _variance_feed(ctx):
    """Where this rung's members are written on the test pass; ``None`` off the scored rungs."""
    if not ctx.emit_reports or ctx.cascade_level is None or ctx.heldout:
        return None
    return {
        "batch_data": ctx.batch_data,
        "batch_index": ctx.batch_idx,
        "rung": rung_tag(ctx.cascade_level, heldout=False),
    }


def record_prediction_scale(self, metrics, pred_scale, *, pre_dc_probe: bool) -> None:
    """Stamp the prediction/target scale relation and warn when the scored output runs hot.

    The warning is for the output the arm reports (the cascade rungs). The t=0 pre-DC
    probe scores the raw proposal before data consistency, which an untrained model
    leaves orders of magnitude above the target; its scale is reported only through
    its ``val_t0_predc_*`` metrics, so it cannot mask or mimic a cascade blow-up.
    Before ``SHORT_RUN_BYPASS_ITERATIONS`` training steps the model is untrained, so the
    same message is logged at INFO and carries the step and floor.
    """
    for key, value in pred_scale.items():
        metrics[f"val_{key}"] = value
    if pre_dc_probe or pred_scale["pred_above_target_fraction"] < self._PRED_SCALE_WARN_FRACTION:
        return
    step = resolve_loop_iteration(self)
    early = step < SHORT_RUN_BYPASS_ITERATIONS
    emit = self.logging_service.log_info if early else self.logging_service.log_warning
    emit(
        "[Validation Scale] "
        f"{pred_scale['pred_above_target_fraction']:.1%} of the prediction "
        f"sits above the target's peak magnitude "
        f"({pred_scale['target_abs_max']:.4g}); pred |max| is "
        f"{pred_scale['pred_target_scale_ratio']:.3g}x the target's. "
        "The prediction is reported as produced -- a saturated or "
        "featureless render here is the model's output, not a saver "
        "artifact. Check the sampler, the normalization inverse, and "
        "whether the model has simply not trained yet."
        + (
            f" [step {step} < {SHORT_RUN_BYPASS_ITERATIONS}: untrained, logged at INFO]"
            if early
            else ""
        )
    )


def image_inputs(self, ctx):
    _decompress_scored = ctx._decompress_scored
    _ensemble_members = ctx._ensemble_members
    _maps_kw = ctx._maps_kw
    _reference = ctx._reference
    _reference_maps = ctx._reference_maps
    batch_idx = ctx.batch_idx
    denom_scale = ctx.denom_scale
    ensemble_std = ctx.ensemble_std
    hr_fakes_for_metrics = ctx.hr_fakes_for_metrics
    is_preds_image = ctx.is_preds_image
    metric_views = ctx.metric_views
    metrics = ctx.metrics
    target_for_metrics = ctx.target_for_metrics
    val_config = ctx.val_config
    self.logging_service.log_debug(
        f"[Validation Metrics] Before transform - "
        f"hr_fakes: {list(hr_fakes_for_metrics.shape)} (ndim={hr_fakes_for_metrics.ndim}), "
        f"target: {list(target_for_metrics.shape)} (ndim={target_for_metrics.ndim})"
    )

    transform = resolve_metric_transform(
        val_config, self.config.metrics, fallback_validation_config=val_config
    ).name

    self.logging_service.log_debug(f"[Validation Transform] Applying transform: {transform}")

    # Use SSOT ValidationMetricsComputer via Base Strategy Helper
    # This unified helper respects both 'domain' and 'transform' settings.
    # Pass denormalized k-space data to transform.
    # Data is already in physical units from denormalization step above.
    # Transform (e.g., ifft_magnitude) will convert to image space while
    # preserving physical amplitude scale for accurate PSNR computation.
    # Pass the CONFIG OBJECT, as gan.py / field_cocycle / the mixin's own
    # validation path all do. This used to pass the resolved `transform`
    # STRING into a parameter read with `_get_config_value`, where every
    # key lookup on a str is None -- so the name was dropped and the
    # function returned its input unchanged (#927).
    # The views keep the complex image the transform held before
    # ``abs()``, so phase metrics are scored on phase (#867).
    if _reference is None:
        metric_views = self._metric_transform_views(
            hr_fakes_for_metrics, target_for_metrics, val_config, **_maps_kw
        )
    elif not sense_adjoint_scored(transform) or _ensemble_members is not None:
        raise ValueError(
            "eval_keep_reference: full pairs the full-coil target with the SENSE "
            f"adjoint of a single prediction; transform={transform!r}, ensemble="
            f"{_ensemble_members is not None} has no such pairing."
        )
    else:
        metric_views = reference_views(hr_fakes_for_metrics, _reference, _reference_maps)
    pred_transformed, target_transformed = metric_views.pred, metric_views.target
    if _ensemble_members is not None:
        ensemble_std = self._ensemble_std_in_metric_domain(
            _ensemble_members,
            denom_scale,
            _decompress_scored,
            target_for_metrics,
            val_config,
            variance_feed=_variance_feed(ctx),
            **_maps_kw,
        )

    # The prediction is NOT clamped to the target's range.
    #
    # Until 2026-08-18 this read::
    #
    #     if not torch.is_complex(pred_transformed):
    #         pred_transformed = torch.clamp(
    #             pred_transformed, min=0.0,
    #             max=target_transformed.abs().max() * 1.1,
    #         )
    #
    # which is a facade in the sense of pitfall #16: it bounded the
    # prediction by a statistic of the GROUND TRUTH, so a model whose
    # output ran hot was silently rewritten into a flat field at
    # ``1.1 * target.abs().max()`` instead of being reported.
    #
    # experiment_11_attention_none, 2026-08-18, is the worked example.
    # Every saved ``fake`` sample at R2x/R8x/R32x was bit-exactly
    # constant at 3.8493783473968506 == float32(3.49943470954895) *
    # float32(1.1), i.e. the ceiling itself and nothing but the
    # ceiling -- reproduced on two independent clusters. The renders
    # were uniformly white, the ``render_windows.json`` sidecars
    # recorded ``finite_min == finite_max``, and PSNR/SSIM were
    # computed against a target-bounded prediction, which flatters a
    # diverged model precisely when it most needs to be visible.
    #
    # Same shape of fix as f504035a8 ("retract the black-fake
    # mechanism; measure it instead") and #179: retract the rewrite,
    # keep the observation. The scale relation is measured below and
    # stamped into the returned metrics, so the next run quantifies
    # what this clamp used to hide.
    record_prediction_scale(
        self,
        metrics,
        self._measure_prediction_scale(pred_transformed, target_transformed),
        pre_dc_probe=bool(ctx.pre_dc_probe),
    )

    # Diagnostic only, so once per validation pass, as one transfer.
    if batch_idx == 0 and self.logging_service.logger.isEnabledFor(logging.INFO):

        def _extent(t: torch.Tensor) -> list[torch.Tensor]:
            m = t.abs() if torch.is_complex(t) else t
            return [m.min(), m.max()]

        p_min, p_max, t_min, t_max = fuse_to_host(
            _extent(pred_transformed) + _extent(target_transformed)
        )
        self.logging_service.log_info(
            f"[METRIC] Unscaled - pred: [{p_min:.4f}, {p_max:.4f}], "
            f"target: [{t_min:.4f}, {t_max:.4f}]"
        )

    # Debug: Log shapes after transform
    self.logging_service.log_debug(
        f"[Validation Metrics] After transform - "
        f"pred: {list(pred_transformed.shape)}, "
        f"target: {list(target_transformed.shape)} | "
        f"pred.ndim={pred_transformed.ndim}, pred.dtype={pred_transformed.dtype}, "
        f"pred.device={pred_transformed.device}"
    )

    # Set vars for tensorboard logging so we don't accidentally inverse-FFT true images!
    log_preds = pred_transformed
    log_targets = target_transformed
    # ``log_inputs`` is deliberately NOT reassigned here, and
    # ``inputs_are_image`` deliberately NOT recomputed: the metric
    # transform runs on predictions/targets only. Rebinding either to a
    # post-transform value would claim a domain change that never
    # happened to ``inputs`` and skip its IFFT. The asymmetry is the point.
    # DERIVED, not asserted (#927). ``_apply_metric_transforms`` has four
    # paths that hand back their input untouched, and this used to read
    # ``= True`` regardless -- so on a no-op the flag claimed a domain
    # change that never happened. Downstream that reaches
    # ``kspace_to_image(already_image=...)``, whose guard then raises and
    # takes every validation image with it: experiment_11_attention_none
    # on 2026-08-08 logged the failure 135 times and wrote ZERO images,
    # while PSNR -- computed over the same unconverted k-space -- read
    # 58 dB with robust_mri_psnr NaN.
    from spectramr.infrastructure.training.utils.domain_inference import (
        metric_transform_produced_image,
    )

    is_preds_image = metric_transform_produced_image(hr_fakes_for_metrics, pred_transformed)
    if not is_preds_image:
        self.logging_service.log_warning(
            f"[Validation Metrics] transform={transform!r} returned its "
            f"input unchanged ({tuple(pred_transformed.shape)}, "
            f"{pred_transformed.dtype}); predictions are NOT image "
            "domain. Images will still render (the visualiser "
            "transforms them), but the metrics for this batch are "
            "computed in the PRE-transform domain -- PSNR over k-space "
            "reads implausibly high and robust_mri_psnr can go NaN. "
            "See issue #927."
        )

    # CRITICAL: Verify shapes are 4D
    if pred_transformed.ndim != 4 or target_transformed.ndim != 4:
        self.logging_service.log_error(
            f"[SHAPE ERROR] Unexpected dimensions after transform: "
            f"pred.ndim={pred_transformed.ndim}, target.ndim={target_transformed.ndim}. "
            f"Expected 4D tensors [B,C,H,W]. "
            f"pred.shape={pred_transformed.shape}, target.shape={target_transformed.shape}"
        )
        raise ValueError(
            f"Dimensions after transform are not 4D. "
            f"pred.shape={pred_transformed.shape}, target.shape={target_transformed.shape}"
        )

    # ✅ SSOT: Direct access to validation domain/transform (trust schema defaults)
    domain = val_config.scoring.domain or "image"
    ctx.domain = domain
    ctx.ensemble_std = ensemble_std
    ctx.is_preds_image = is_preds_image
    ctx.log_preds = log_preds
    ctx.log_targets = log_targets
    ctx.metric_views = metric_views
    ctx.pred_transformed = pred_transformed
    ctx.target_transformed = target_transformed
    ctx.transform = transform
