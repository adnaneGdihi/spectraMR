"""Per-rung timestep stage of the validation step."""

import torch

from spectramr.core.cascading_validation import legacy_linear_timestep
from spectramr.core.device_backend import current_accelerator_backend
from spectramr.infrastructure.training.strategies.diffusion.stage_skip import SKIP
from spectramr.models.diffusion.cold_rung import RungStatus, rung_for_acceleration


def rung_timestep(self, ctx):
    _is_heldout = ctx._is_heldout
    _levels_skipped = ctx._levels_skipped
    accel = ctx.accel
    batch_size = ctx.batch_size
    input_batch = ctx.input_batch
    max_t = ctx.max_t
    min_t = ctx.min_t
    num_timesteps = ctx.num_timesteps
    sched_accelerator = ctx.sched_accelerator
    t_used = ctx.t_used
    # The per-rung clear obeys the same switch as the pre-validation one.
    clear_cache = self.config.validation.empty_cache_before_validation
    backend = current_accelerator_backend()
    if clear_cache and backend is not None:
        backend.empty_cache()

    base_accel = self.config.undersampling.base_acceleration
    max_accel = self.config.undersampling.max_acceleration
    span = max(1.0, max_accel - base_accel)

    # No clamp on the schedule path (#1295): the band survives only on
    # the linear fallback, where there is no schedule to be faithful to.
    acceleration_realized: float | None = None
    if sched_accelerator is not None and hasattr(sched_accelerator, "timestep_for_acceleration"):
        # One owner for "the rung for R" (#2883), shared with predict. It
        # raises for a declared-but-unrealised rung (#1171, a config
        # defect) and reports every other refusal as a status, which
        # this loop records as a skipped level (#1303).
        rung = rung_for_acceleration(sched_accelerator, accel, num_timesteps)
        if rung.status is RungStatus.NOT_DECLARED:
            self.logging_service.log_warning(
                f"[Cascading Validation] R={accel}x is not in "
                f"acceleration.acceleration_range under "
                f"schedule_type='step' ({rung.error}); skipping level."
            )
            if not _is_heldout:
                _levels_skipped[accel] = "not-in-acceleration_range"
            return SKIP
        t_used = int(rung.timestep)
        _rt = rung.round_trip
        if rung.status is RungStatus.ROUND_TRIP_MISMATCH:
            self.logging_service.log_warning(
                f"[Cascading Validation] R={accel}x resolves to "
                f"t={t_used}, which the schedule decodes back to "
                f"R={_rt.realized:.4f} — {_rt.reason} (tolerance "
                f"{_rt.tolerance:.4g}; "
                f"[base_acceleration, max_acceleration] = "
                f"[{base_accel}, {max_accel}]). Skipping the level "
                f"rather than publishing a mislabelled column."
            )
            if not _is_heldout:
                _levels_skipped[accel] = f"round-trip-mismatch: realized R={_rt.realized:.4f}"
            return SKIP
        if rung.status is RungStatus.IDENTITY:
            self.logging_service.log_warning(
                f"[Cascading Validation] R={accel}x realises "
                f"R={_rt.realized:.4f} at t={t_used} -- a fully "
                f"sampled (identity) mask, which measures nothing "
                f"and would inflate best-metric selection. "
                f"Skipping the level."
            )
            if not _is_heldout:
                _levels_skipped[accel] = f"realizes-identity-mask: R={_rt.realized:.4f}"
            return SKIP
        acceleration_realized = rung.realized
    else:
        # Linear fallback for legacy strategies without a mask
        # generator. Same formula, and the same band clamp, as
        # before this fix: with no accelerator wired there is no
        # forward schedule to check the answer against, so the
        # conservative band is all that is left. `t_ideal` here can
        # legitimately exceed T-1 (the formula is unbounded above
        # `max_acceleration`), which is what the clamp is for.
        t_ideal = num_timesteps * (accel - base_accel) / span
        t_used = legacy_linear_timestep(
            acceleration=accel,
            base_acceleration=base_accel,
            max_acceleration=max_accel,
            num_timesteps=num_timesteps,
        )
        if t_used != int(t_ideal) and not self._cascade_clamp_warned:
            # Once per strategy, not once per validation cycle: the
            # cascade runs every val batch and this would otherwise
            # be thousands of identical lines.
            self._cascade_clamp_warned = True
            self.logging_service.log_warning(
                f"[Cascading Validation] No schedule-aware "
                f"accelerator is wired, so the legacy linear "
                f"inverse is in use and its timestep for R={accel}x "
                f"({int(t_ideal)}) was clamped into "
                f"[{min_t}, {max_t}] -> {t_used}. The "
                f"`acceleration_level` column therefore names a "
                f"REQUESTED level that may not be the measured one, "
                f"and `acceleration_realized` is left empty because "
                f"nothing here can decode it. Further occurrences "
                f"are suppressed."
            )

    # [DATA LEAKAGE FIX] Curriculum capping REMOVED from validation.
    # Validation must evaluate the full acceleration range for honest
    # metrics.  Capping forced all levels to R=2x early in training,
    # producing near-identity masks and inflating PSNR to ~70 dB.

    timestep = torch.full(
        (batch_size,),
        t_used,
        dtype=torch.long,
        device=input_batch.device,
    )
    timestep_int = t_used

    self.logging_service.log_debug(
        f"[Cascading Validation] R={accel}x → timestep={t_used} "
        f"(realises R="
        f"{'unknown' if acceleration_realized is None else f'{acceleration_realized:.4f}'}"
        f", horizon [0, {num_timesteps - 1}])"
    )
    ctx.acceleration_realized = acceleration_realized
    ctx.t_used = t_used
    ctx.timestep = timestep
    ctx.timestep_int = timestep_int
