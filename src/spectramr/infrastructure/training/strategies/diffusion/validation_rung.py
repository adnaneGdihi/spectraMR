"""Per-rung predict-and-score stage of the validation step."""

import contextlib

from spectramr.core.cascading_validation import build_cascade_row
from spectramr.infrastructure.training.strategies.diffusion.stage_skip import SKIP
from spectramr.infrastructure.training.strategies.mixins.validation_targets import (
    score_validation_targets,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import ResidualRung
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    batch_unwhitener,
    to_raw_basis,
)
from spectramr.infrastructure.training.utils.held_out_severity import held_out_acceleration_key
from spectramr.models.interfaces.bottleneck import held_out_scoring


def rung_score(self, ctx):
    _curriculum_cap = ctx._curriculum_cap
    _is_heldout = ctx._is_heldout
    _l4_decompress = ctx._l4_decompress
    _l4_enabled = ctx._l4_enabled
    _l4_needs_ifft = ctx._l4_needs_ifft
    _levels_beyond_cap = ctx._levels_beyond_cap
    _levels_evaluated = ctx._levels_evaluated
    accel = ctx.accel
    acceleration_realized = ctx.acceleration_realized
    all_metrics = ctx.all_metrics
    batch_data = ctx.batch_data
    batch_idx = ctx.batch_idx
    cascade_predictions = ctx.cascade_predictions
    cascade_rows = ctx.cascade_rows
    hr_fakes = ctx.hr_fakes
    input_batch = ctx.input_batch
    kwargs = ctx.kwargs
    scale_factor = ctx.scale_factor
    t_used = ctx.t_used
    target_batch = ctx.target_batch
    timestep = ctx.timestep
    # The reverse trajectory starts where THIS rung's data actually
    # is. Without it every rung replayed the fully-degraded schedule:
    # at R=2 the input sits at t=1, so the 27 steps above it had a
    # ``mask_next`` already inside the observed support and could not
    # write a single coefficient (#535/#1388).
    # A held-out point never gives the embedding row (models.interfaces.bottleneck).
    with held_out_scoring() if _is_heldout else contextlib.nullcontext():
        hr_fakes = self._generate_validation_prediction(
            input_batch,
            target_batch,
            timestep,
            batch_data,
            kwargs,
            start_timestep=t_used,
            with_second_repetition=True,
            accel=float(accel),
        )

    if hr_fakes is None:
        # Held-out severities are an opt-in robustness readout; losing
        # one degrades that readout and nothing else, so it stays a
        # recorded skip.
        if _is_heldout:
            self.logging_service.log_warning(
                f"[Cascading Validation] held-out R={accel}x: prediction "
                f"returned None, skipping point."
            )
            return SKIP
        # An in-distribution rung is different: every consumer below
        # (the cascade mean, the accel gap, the L4 gate) is defined
        # over the WHOLE ladder, and dropping a rung silently makes a
        # partially-failed validation outscore a complete one (#1303).
        #
        # Raising is what makes the existing machinery correct rather
        # than adding new machinery: `_run_validation` catches
        # per-batch, so this batch contributes NO keys instead of a
        # partial dict — which also keeps it out of the per-key /
        # global-count averaging asymmetry in #1323. If the failure is
        # systematic rather than transient, every batch raises,
        # `val_count` reaches 0 and the F36 guard turns it fatal.
        #
        # A generation error now propagates on its own; None here
        # means the generator returned no prediction without raising.
        raise RuntimeError(
            f"[Cascading Validation] in-distribution R={accel}x produced no "
            f"prediction (the generator returned None without raising). "
            f"Refusing to report a cascade that "
            f"is missing a severity level: val_*_mean would then be an "
            f"average over whichever levels survived, under the same column "
            f"name a complete cascade uses, so a degraded run would score "
            f"HIGHER than a healthy one (#1303)."
        )

    # Before the metrics call: it pops the rung's zero-filled input and
    # mask, which this snapshot shows. Reuses hr_fakes, so no second sampler.
    if accel == 8 and not _is_heldout and batch_idx == 0:
        with self.snapshot_source("val"):
            _u = batch_unwhitener(batch_data, self.config)
            _rung = self._residual_rung
            self._emit_cascade_val_snapshot(
                to_raw_basis(hr_fakes, _u),
                to_raw_basis(target_batch, _u),
                accel=accel,
                timestep=t_used,
                residual_sample=(
                    to_raw_basis(_rung.members[0], _u) if isinstance(_rung, ResidualRung) else None
                ),
            )

    level_metrics = score_validation_targets(
        self,
        self._compute_validation_metrics,
        hr_fakes,
        target_batch,
        batch_data,
        input_batch=input_batch,
        timestep=timestep,
        scale_factor=scale_factor,
        batch_idx=batch_idx,
        cascade_level=float(accel),
        heldout=_is_heldout,
        timestep_used=t_used,
        acceleration_realized=acceleration_realized,
    )

    # What the reverse loop actually ran for THIS rung, merged into
    # the same dict so it reaches both the suffixed and the tall
    # representation without either growing a second name list.
    # Read here rather than inside `_compute_validation_metrics`:
    # this is the only frame that knows the rung's own `t_used`,
    # which the reveal partition is defined against.
    # Raw coils, as _compute_validation_metrics scores them (band attribution).
    _u = batch_unwhitener(batch_data, self.config)
    level_metrics.update(
        self._reverse_trajectory_metrics(
            to_raw_basis(hr_fakes, _u), to_raw_basis(target_batch, _u), t_used
        )
    )

    # L4 gate: capture the per-level prediction as an IMAGE
    # (iFFT RSS magnitude) before we free it, so the per-pixel
    # structural spread is measured in the domain the DC blob
    # appears (not k-space, which would under-detect it).
    # Only in-distribution levels feed the DC-blob input-dependence
    # gate (it is indexed against _CASCADING_LEVELS); held-out points
    # are an additional robustness readout, not part of that gate.
    if _l4_enabled and not _is_heldout:
        cascade_predictions.append(
            self._cascade_prediction_image(
                to_raw_basis(hr_fakes.detach(), _u),
                _l4_needs_ifft,
                decompress=_l4_decompress,
            )
        )

    # Explicitly free prediction tensor to reclaim GPU memory before next level.
    del hr_fakes

    # Two representations of ONE evaluation, both from this pass.
    #
    # (a) Suffixed, flat. Load-bearing, not legacy: the L4
    #     input-dependence gate, `_stamp_accel_psnr_gap` and the
    #     acceleration-ladder check below all index `all_metrics`
    #     by `val_*_<R>x`. Dropping it to "clean up" would silently
    #     disable the DC-blob gate (pitfall #20) while everything
    #     still looked green.
    # (b) Tall. One row per severity point with the level and the
    #     timestep as VALUES -- what the CSV consumes (#697).
    for key, value in level_metrics.items():
        all_metrics[held_out_acceleration_key(accel, key) if _is_heldout else f"{key}_{accel}x"] = (
            value
        )

    # `t_used` is already a Python scalar, so this costs no GPU
    # sync (perf rule: no `.item()` in the loop).
    #
    # `acceleration_level` is what was ASKED for; the row now also
    # carries what the schedule decoded `t_used` back to (#1295).
    # The timestep alone made a divergence visible only to a reader
    # willing to re-run the inversion; the pair makes it a
    # subtraction. It is `None` on the linear-fallback path, where
    # nothing can decode it -- an honest blank rather than a
    # restatement of the request.
    cascade_rows.append(
        build_cascade_row(
            acceleration_level=accel,
            heldout=_is_heldout,
            timestep=t_used,
            metrics=level_metrics,
            acceleration_realized=acceleration_realized,
            input_fingerprint=self._rung_input_fingerprint,
        )
    )
    self._rung_input_fingerprint = None

    if not _is_heldout:
        _levels_evaluated.append(accel)
        if _curriculum_cap is not None and t_used >= _curriculum_cap:
            _levels_beyond_cap.append(accel)
