"""Stage 6 of the validation metric pass: merge and report."""

import logging

from spectramr.core.metrics.outcome import first_not_applicable
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import merge_metric_passes
from spectramr.infrastructure.training.strategies.measured_map_family_scoring import (
    base_pass_scored_family,
    family_from_base_pass,
    measured_map_family,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import MeasuredMapStash
from spectramr.infrastructure.training.utils.coil_reference import (
    kept_coverage_fraction,
    reference_views,
)
from spectramr.infrastructure.training.utils.metric_data_range import (
    physical_unit_slice_range_kwargs,
)


def merge_and_report(self, ctx):
    _measured_maps = ctx._measured_maps
    _model_refs = ctx._model_refs
    _reference = ctx._reference
    _reference_maps = ctx._reference_maps
    _rung_mask = ctx._rung_mask
    _score_maps = ctx._score_maps
    _zf_image = ctx._zf_image
    computer = ctx.computer
    domain = ctx.domain
    dynamic_data_range = ctx.dynamic_data_range
    ensemble_std = ctx.ensemble_std
    hr_fakes_for_metrics = ctx.hr_fakes_for_metrics
    is_cold_diffusion = ctx.is_cold_diffusion
    k = ctx.k
    measurement_aware = ctx.measurement_aware
    metric_views = ctx.metric_views
    metrics = ctx.metrics
    pred_transformed = ctx.pred_transformed
    range_target = ctx.range_target
    target_for_metrics = ctx.target_for_metrics
    target_transformed = ctx.target_transformed
    transform = ctx.transform
    zf_for_metrics = ctx.zf_for_metrics
    zf_metrics = ctx.zf_metrics
    # The measured-map family, scored on the SAME prediction; before
    # the full pass below for the ``last_not_applicable`` reason above.
    # Maps equal to the primary pass's (guaranteed_core) re-score its own
    # inputs, so the family is then read off that pass after it runs.
    _family_in_primary = (
        _reference is None
        and is_cold_diffusion
        and isinstance(_measured_maps, MeasuredMapStash)
        and _measured_maps.maps is not None
        and base_pass_scored_family(
            _measured_maps,
            _score_maps
            if _score_maps is not None
            else self._select_batch_compatible_smaps(hr_fakes_for_metrics.shape[0]),
            computer,
            _model_refs,
            self._ZF_BASELINE_METRICS,
        )
    )
    measured_family = (
        {}
        if _family_in_primary
        else measured_map_family(
            self,
            _measured_maps,
            hr_fakes_for_metrics,
            target_for_metrics,
            zf_for_metrics,
            computer,
            _rung_mask,
            transform,
            dynamic_data_range,
            references=_model_refs,
            image_views=None
            if _reference is None
            else lambda p, _t, m: reference_views(p, _reference, _reference_maps, pred_maps=m),
        )
    )

    _primary = dict(
        metric_views.compute(
            computer,
            data_range=dynamic_data_range,
            **physical_unit_slice_range_kwargs(range_target),
        )
    )
    unscaled_metrics = merge_metric_passes(_primary, measurement_aware)
    if _family_in_primary:
        measured_family = family_from_base_pass(
            _measured_maps.maps, transform, _primary, _zf_image, measurement_aware
        )

    self.logging_service.log_debug(f"Computed metrics: {list(unscaled_metrics.keys())}")

    # Format metrics strings for logging
    unscaled_str = " | ".join(f"{k}: {v:.4f}" for k, v in unscaled_metrics.items())

    # Log diagnostic info with both unscaled and scaled metrics
    self.logging_service.log_info(
        f"[Validation Metrics] Input: {list(hr_fakes_for_metrics.shape)} (hr_fakes) | "
        f"Domain: {domain} | Transform: {transform} | "
        f"Final Shape: {list(pred_transformed.shape)}"
    )
    # Log validation metrics only if logging enabled
    if self.logging_service.logger.isEnabledFor(logging.INFO):
        self.logging_service.log_info(f"[Validation Metrics] UNSCALED: {unscaled_str}")

    # Store metrics from unscaled predictions only.
    # One key per value. ``val_{k}_unscaled`` was an exact
    # byte-for-byte alias of ``val_{k}`` -- same ``v``, same loop --
    # so it doubled this dict for no information, and the DDP
    # all-reduce packs sorted(keys) positionally, making every
    # duplicate a real collective payload. Its only reader was a
    # ``.get(primary, .get(alias))`` fallback that could never fire.
    for k, v in unscaled_metrics.items():
        metrics[f"val_{k}"] = v
    metrics.update(measured_family)
    if _reference is not None:
        # Share of the object the kept coils cover: the support the image rows read.
        metrics["val_kept_coverage_fraction"] = kept_coverage_fraction(
            _reference_maps, _reference.keep
        )

    # Ensemble spread and coverage, AFTER the loop above: an arm
    # that also lists ``empirical_coverage`` in ``metrics.compute``
    # gets the computer's declared N/A (NaN) for it there, and the
    # loop would overwrite a value written earlier.
    if ensemble_std is not None:
        for _e_k, _e_v in self._ensemble_metrics(
            pred_transformed, target_transformed, ensemble_std
        ).items():
            metrics[f"val_{_e_k}"] = _e_v

    # Signed, NOT oriented to "positive is better".
    # ``metric_higher_is_better`` -- the single direction resolver
    # for the metrics tracker, early stopping and the leaderboard -- resolves an unknown key by the longest
    # known metric name inside it, so ``val_zf_delta_hfen``
    # resolves through ``hfen`` to "lower is better". A RAW
    # ``model - baseline`` is correct under exactly that rule for
    # both directions at once (a better PSNR raises the delta, a
    # better HFEN lowers it); an oriented "gain" would be read
    # backwards for every lower-is-better metric by every one of
    # those consumers.
    for k, v in zf_metrics.items():
        if k in unscaled_metrics:
            marked = first_not_applicable(unscaled_metrics[k], v)
            metrics[f"val_zf_delta_{k}"] = marked if marked is not None else unscaled_metrics[k] - v
