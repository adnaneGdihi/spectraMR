"""Epilogue stage of the validation step: cascade summary and stamps."""

from spectramr.core.cascading_validation import reconcile_skipped_levels
from spectramr.core.metrics.offgrid_partition import offgrid_bases
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _ZF_NORMALISED_BAND_METRICS,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import (
    measured_maps_declared,
    measured_mean_bases,
)
from spectramr.infrastructure.training.strategies.selection_rules import apply_selection_rule


def epilogue(self, ctx):
    _CASCADING_LEVELS = ctx._CASCADING_LEVELS  # noqa: N806
    _curriculum_cap = ctx._curriculum_cap
    _levels_beyond_cap = ctx._levels_beyond_cap
    _levels_evaluated = ctx._levels_evaluated
    _levels_skipped = ctx._levels_skipped
    all_metrics = ctx.all_metrics
    batch_data = ctx.batch_data
    batch_idx = ctx.batch_idx
    cascade_predictions = ctx.cascade_predictions
    input_batch = ctx.input_batch
    kwargs = ctx.kwargs
    scale_factor = ctx.scale_factor
    target_batch = ctx.target_batch
    timestep = ctx.timestep
    timestep_int = ctx.timestep_int
    # ---- Cascade completeness (#1303) ----
    # Everything below is defined over the WHOLE in-distribution ladder.
    # Before this, a cascade that lost a rung was indistinguishable from
    # one that did not: the mean was taken over "whatever survived" under
    # the same column name, so a degraded run scored HIGHER than a healthy
    # one. Stamp the ladder's shape as DATA so the CSV, provenance and any
    # downstream reader can tell the two apart without inferring it.
    # Belt AND braces: a recorded skip OR a short evaluated list both mean
    # incomplete. The count is not redundant -- it is what keeps a future
    # `continue` that forgets to record itself from reading as complete.
    #
    # That covers the VERDICT. The REASON was still by convention -- each
    # `continue` records why before it leaves -- and a convention holds
    # only until the next `continue` is written. #1295 adds two of them
    # (a round-trip mismatch and an identity mask), neither of which
    # records, and the two branches merge without a textual conflict: the
    # count would correctly report the cascade incomplete while the
    # warning printed `skipped {}` beside a short evaluated list, stating
    # a contradiction and naming no cause on the one line an operator
    # reads to find out what happened.
    #
    # So derive the unaccounted-for rungs instead of trusting every exit
    # to speak up. Ordered BEFORE `_cascade_complete` so the verdict is
    # bit-identical either way (a derived entry only ever fires in the
    # case the length check already caught); this buys the diagnosis, not
    # a new failure mode. Held-out points are excluded by construction --
    # `_CASCADING_LEVELS` is the in-distribution ladder only.
    _levels_skipped = reconcile_skipped_levels(
        _CASCADING_LEVELS, _levels_evaluated, _levels_skipped
    )
    _cascade_complete = not _levels_skipped and len(_levels_evaluated) == len(_CASCADING_LEVELS)
    all_metrics["val_cascade_levels_expected"] = float(len(_CASCADING_LEVELS))
    all_metrics["val_cascade_levels_evaluated"] = float(len(_levels_evaluated))
    all_metrics["val_cascade_complete"] = 1.0 if _cascade_complete else 0.0
    all_metrics["val_cascade_levels_beyond_curriculum"] = float(len(_levels_beyond_cap))
    if _levels_beyond_cap and self._beyond_cap_warned != tuple(_levels_beyond_cap):
        self._beyond_cap_warned = tuple(_levels_beyond_cap)
        self.logging_service.log_warning(
            f"[Cascading Validation] R={_levels_beyond_cap}x are scored at timesteps "
            f"the curriculum has not opened yet (cap t<{_curriculum_cap}); their "
            f"columns and `val_*_mean` grade rungs with no training draws."
        )
    if not _cascade_complete:
        self.logging_service.log_warning(
            f"[Cascading Validation] INCOMPLETE cascade: evaluated "
            f"{sorted(_levels_evaluated)} of {list(_CASCADING_LEVELS)}; "
            f"skipped {_levels_skipped}. `val_*_mean` is NOT stamped for "
            f"this validation — the partial average is published as "
            f"`val_*_mean_partial` instead, so it cannot be compared "
            f"against, or selected on, as if it were the full-ladder mean "
            f"(#1303)."
        )

    # ---- L4 input-dependence sanity gate (2026-05-30) ----
    self._apply_input_dependence_gate(all_metrics, cascade_predictions, _CASCADING_LEVELS)

    # ---- Across-R PSNR gap (the DC-blob signal, 2026-06-02) ----
    self._stamp_accel_psnr_gap(all_metrics, _CASCADING_LEVELS)

    # ---- Cascade MEAN (the non-pathological selection target, 2026-06-08) ----
    # 2026-07-29: pass the CONFIGURED validation metrics. Previously the set was
    # hardcoded to psnr/robust_mri_psnr, so declaring e.g. `hfen` in
    # validation.metrics produced val_hfen_<R>x columns but no val_hfen_mean —
    # and an arm selecting on it selected on a key that never existed (#18).
    _configured = self._configured_validation_metrics()
    _mean_bases = [
        *_configured,
        *self._ENSEMBLE_METRICS,
        *measured_mean_bases(_configured, self._MEASUREMENT_AWARE_METRICS),
    ]
    _band_metrics = list(_ZF_NORMALISED_BAND_METRICS)
    if self._process_degrades_off_grid():
        # The per-rung columns carry coverage labels, so their means do too.
        _mean_bases = offgrid_bases(_mean_bases, self._MEASUREMENT_AWARE_METRICS)
        _band_metrics = offgrid_bases(_band_metrics, self._MEASUREMENT_AWARE_METRICS)
    self._stamp_accel_mean(all_metrics, _CASCADING_LEVELS, _mean_bases, complete=_cascade_complete)
    self._stamp_zf_normalised_mean(all_metrics, _CASCADING_LEVELS, complete=_cascade_complete)
    # k-space-side counterparts, reported never selected: HFEN is blind to phase and to
    # whether the unacquired bins were filled or smoothed.
    for _band_metric in _band_metrics:
        self._stamp_zf_normalised_mean(
            all_metrics,
            _CASCADING_LEVELS,
            complete=_cascade_complete,
            metric=_band_metric,
        )
    # Selection composite over the stamped ring and guard metrics; ``none`` emits nothing.
    all_metrics.update(
        apply_selection_rule(
            self.config.validation.selection.rule,
            all_metrics,
            self.config.validation.selection,
            complete=_cascade_complete,
        )
    )
    if measured_maps_declared(self.config):
        # The selector's measured-map counterpart; reported, never selected on.
        self._stamp_zf_normalised_mean(
            all_metrics,
            _CASCADING_LEVELS,
            complete=_cascade_complete,
            metric="hfen_measmaps",
        )

    # ---- Gated feature-insertion hallucination test (#3) ----
    all_metrics.update(
        self._maybe_hallucination_metrics(
            target_batch,
            input_batch,
            timestep,
            batch_data,
            kwargs,
            start_timestep=timestep_int,
        )
    )

    # ---- Terminal (t=0) rung, pre-DC (#1682) ----
    # The cascade above evaluates R=2/8/32 (t=1/14/28) and stops. t=0 is
    # never a rung, and post-DC it could not be one: every bin is
    # acquired there, so the output is the input. Read pre-DC instead.
    all_metrics.update(
        self._t0_pre_dc_probe_metrics(
            target_batch, input_batch, batch_data, scale_factor, batch_idx
        )
    )
