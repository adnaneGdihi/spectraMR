"""DiffusionValidationMetrics: the validation metric pass of DiffusionTrainingStrategy."""

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.strategies.diffusion.metrics_basis import scoring_basis
from spectramr.infrastructure.training.strategies.diffusion.metrics_image import image_inputs
from spectramr.infrastructure.training.strategies.diffusion.metrics_loss import loss_terms
from spectramr.infrastructure.training.strategies.diffusion.metrics_merge_stage import (
    merge_and_report,
)
from spectramr.infrastructure.training.strategies.diffusion.metrics_passes import metric_passes
from spectramr.infrastructure.training.strategies.diffusion.metrics_scale import (
    scale_and_rung_state,
)


@dataclass(slots=True)
class MetricsContext:
    _calibration: Any = None
    _decompress_scored: Any = None
    _ensemble_members: Any = None
    _gain_proposals: Any = None
    _guide_proposals: Any = None
    _heldout_for_metrics: Any = None
    _log_scaled: Any = None
    _maps_kw: Any = None
    _measured_maps: Any = None
    _model_refs: Any = None
    _reference: Any = None
    _reference_maps: Any = None
    _residual: Any = None
    _rung_acquired: Any = None
    _rung_mask: Any = None
    _scale_source: Any = None
    _score_maps: Any = None
    _zf_image: Any = None
    _zf_measurement: Any = None
    batch_data: Any = None
    batch_idx: Any = None
    cascade_level: Any = None
    computer: Any = None
    denom_scale: Any = None
    domain: Any = None
    dynamic_data_range: Any = None
    emit_reports: Any = None
    ensemble_std: Any = None
    heldout: Any = None
    hr_fakes: Any = None
    hr_fakes_for_metrics: Any = None
    input_batch: Any = None
    inputs_are_image: Any = None
    is_cold_diffusion: Any = None
    is_preds_image: Any = None
    k: Any = None
    log_inputs: Any = None
    log_preds: Any = None
    log_targets: Any = None
    loss_pred: Any = None
    loss_target: Any = None
    measurement_aware: Any = None
    metric_views: Any = None
    metrics: Any = None
    pre_dc_probe: Any = None
    pred_transformed: Any = None
    range_target: Any = None
    scale_factor: Any = None
    target_batch: Any = None
    target_for_metrics: Any = None
    target_transformed: Any = None
    timestep: Any = None
    transform: Any = None
    val_config: Any = None
    zf_for_metrics: Any = None
    zf_metrics: Any = None


class DiffusionValidationMetrics:
    def __init__(self, host) -> None:
        self.host = host

    def run(
        self,
        hr_fakes: torch.Tensor,
        target_batch: torch.Tensor,
        input_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        scale_factor: torch.Tensor,
        batch_idx: int = 0,
        cascade_level: float | None = None,
        heldout: bool = False,
        timestep_used: int | None = None,
        acceleration_realized: float | None = None,
        emit_reports: bool = True,
        pre_dc_probe: bool = False,
    ) -> dict[str, float]:
        return _run(
            self.host,
            hr_fakes,
            target_batch,
            input_batch,
            timestep,
            batch_data,
            scale_factor,
            batch_idx,
            cascade_level,
            heldout,
            timestep_used,
            acceleration_realized,
            emit_reports,
            pre_dc_probe,
        )


def _run(
    self,
    hr_fakes: torch.Tensor,
    target_batch: torch.Tensor,
    input_batch: torch.Tensor,
    timestep: torch.Tensor,
    batch_data: Any,
    scale_factor: torch.Tensor,
    batch_idx: int = 0,
    cascade_level: float | None = None,
    heldout: bool = False,
    timestep_used: int | None = None,
    acceleration_realized: float | None = None,
    emit_reports: bool = True,
    pre_dc_probe: bool = False,
) -> dict[str, float]:
    self.logging_service.log_info(
        f"[DIAGNOSTIC] _compute_validation_metrics ENTRY: "
        f"hr_fakes={list(hr_fakes.shape)}, target={list(target_batch.shape)}, "
        f"hr_complex={torch.is_complex(hr_fakes)}, tgt_complex={torch.is_complex(target_batch)}"
    )
    ctx = MetricsContext()
    ctx.emit_reports = emit_reports
    ctx.pre_dc_probe = pre_dc_probe
    ctx.hr_fakes = hr_fakes
    ctx.scale_factor = scale_factor
    ctx.target_batch = target_batch
    scale_and_rung_state(self, ctx)
    ctx.batch_data = batch_data
    ctx.cascade_level = cascade_level
    ctx.emit_reports = emit_reports
    ctx.heldout = heldout
    ctx.hr_fakes = hr_fakes
    ctx.input_batch = input_batch
    ctx.target_batch = target_batch
    scoring_basis(self, ctx)
    hr_fakes_for_metrics = ctx.hr_fakes_for_metrics
    inputs_are_image = ctx.inputs_are_image
    is_preds_image = ctx.is_preds_image
    log_inputs = ctx.log_inputs
    log_preds = ctx.log_preds
    log_targets = ctx.log_targets
    target_for_metrics = ctx.target_for_metrics

    ctx.batch_data = batch_data
    ctx.batch_idx = batch_idx
    ctx.input_batch = input_batch
    ctx.timestep = timestep
    loss_terms(self, ctx)
    metrics = ctx.metrics

    # ✅ SSOT: Direct access to validation config (trust schema)
    val_config = self.config.validation
    if val_config and val_config.scoring.enable_image_metrics:
        ctx.batch_idx = batch_idx
        ctx.val_config = val_config
        image_inputs(self, ctx)
        domain = ctx.domain
        is_preds_image = ctx.is_preds_image
        log_preds = ctx.log_preds
        log_targets = ctx.log_targets
        pred_transformed = ctx.pred_transformed
        transform = ctx.transform

        # transform is already extracted above

        try:
            ctx.batch_idx = batch_idx
            ctx.emit_reports = emit_reports
            ctx.val_config = val_config
            metric_passes(self, ctx)

            merge_and_report(self, ctx)

        except Exception as e:
            self.logging_service.log_error(f"[Validation Metrics] Computer failed: {e}")
            # Log what we tried
            self.logging_service.log_info(
                f"[Validation Metrics] Input: {list(hr_fakes_for_metrics.shape)} (hr_fakes) | "
                f"Domain: {domain} | Transform: {transform} | "
                f"Final Shape: {list(pred_transformed.shape)} | Error: {e!s}"
            )
            raise

    # Federated cross-contrast metadata published by the M4Raw dataset
    # (see m4raw_dataset.py, cross-contrast branch). May be absent for
    # single-contrast datasets and for older cached batches — the logger
    # treats ``None`` as "render the full stack".
    _fed_start = read_batch_field(batch_data, "federated_target_channel_start")

    # Per-case identity for `per_call_metrics.csv`. The cascade feeds that
    # sink once per (batch, rung), so without these columns a 45-batch x
    # 3-rung sweep wrote 135 rows under three `case_id` labels -- every
    # number present, nothing saying which volume or which acceleration
    # produced it. Built here because this is the only frame where the rung
    # (`cascade_level`, `timestep_used`, `heldout`) and the batch identity
    # (`batch_data`) are both in scope.
    _case_context: dict[str, Any] = {
        "acceleration_level": (None if cascade_level is None else float(cascade_level)),
        "acceleration_realized": acceleration_realized,
        "timestep": timestep_used,
        "heldout": bool(heldout),
        "batch_index": int(batch_idx),
    }
    # Local import for the same reason `feed_report_case_recorder` is
    # imported locally further down: `metrics_mixin` reaches back into this
    # package, so a module-level edge closes a cycle.
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        summarize_batch_identity,
    )

    _case_context.update(summarize_batch_identity(batch_data))

    # `emit_reports=False` exists for readouts that SCORE a second
    # prediction from the same batch -- the t=0 pre-DC probe (#1682). This
    # one call is not only the TensorBoard writer: it also carries
    # `context=_case_context` into `feed_report_case_recorder`
    # (`_log_validation_images_to_tensorboard`, further down), so a second
    # invocation would add a report row per batch AND, with
    # `cascade_level=None`, take the legacy single-prefix path that
    # overwrote the cascade renders -- the "experiment_11 fake images
    # doubled" regression this method's own docstring records. The probe
    # wants the numbers, not a second set of images keyed the same way.
    #
    # The third argument is `log_inputs`, NOT the raw `input_batch`, and
    # `inputs_are_image` is its OWN domain flag (#1684): inputs must cross
    # the same decompress_for_view + denom_scale + domain seam as the
    # predictions and targets beside them. Passing `input_batch` here is a
    # pinned regression -- it is one of #1684's planted violations.
    if emit_reports:
        self._log_validation_images_to_tensorboard(
            log_preds,
            log_targets,
            log_inputs,
            metrics,
            batch_idx=batch_idx,
            is_image_domain=is_preds_image,
            inputs_are_image=inputs_are_image,
            cascade_level=cascade_level,
            federated_target_channel_start=_fed_start,
            context=_case_context,
        )

    # Add timestep stats
    # Left as tensors: ``_convert_metrics_to_floats`` transfers every tensor
    # metric in one fused sync.
    metrics["val_timestep_mean"] = timestep.float().mean().detach()
    metrics["val_pred_mean"] = (
        (
            hr_fakes_for_metrics.abs()
            if torch.is_complex(hr_fakes_for_metrics)
            else hr_fakes_for_metrics
        )
        .mean()
        .detach()
    )
    metrics["val_target_mean"] = (
        (target_for_metrics.abs() if torch.is_complex(target_for_metrics) else target_for_metrics)
        .mean()
        .detach()
    )

    return self._convert_metrics_to_floats(metrics)
