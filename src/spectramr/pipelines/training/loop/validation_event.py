"""The evaluation gate and the in-training validation event."""

from __future__ import annotations

import logging
import time

from spectramr.core.wall_clock import VALIDATION_SAFETY_FACTOR
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.pipelines.training.gates import _is_epoch_boundary
from spectramr.pipelines.training.loop.cadence import _set_optimizer_eval_mode
from spectramr.pipelines.training.loop.cascade import _drain_cascade_rows
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome
from spectramr.pipelines.training.loop.divergence import _stop_on_divergence
from spectramr.pipelines.training.validation.run import _run_validation

logger = logging.getLogger(__name__)


def resolve_eval_gate(ctx: LoopContext, iteration) -> StepOutcome | None:
    _has_train_loader = ctx._has_train_loader
    _last_val_seconds = ctx._last_val_seconds
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_interval = ctx.checkpoint_interval
    diverged_at = ctx.diverged_at
    epoch = ctx.epoch
    eval_interval = ctx.eval_interval
    eval_interval_epochs = ctx.eval_interval_epochs
    eval_on_epoch = ctx.eval_on_epoch
    is_main_process = ctx.is_main_process
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    losses_history = ctx.losses_history
    nonfinite_monitor = ctx.nonfinite_monitor
    pipeline = ctx.pipeline
    train_loader_len = ctx.train_loader_len
    wall_clock_budget = ctx.wall_clock_budget
    wall_clock_yield = ctx.wall_clock_yield
    # Validation Trigger Logic
    # 1. Standard interval check
    time_for_eval = iteration % eval_interval == 0

    # 2. Epoch boundary check (if enabled), on the loader length and
    # presence flag bound before the loop: a missing/empty loader is NOT an
    # epoch boundary (train_loader_len's fallback of 1 would make every step one).
    is_epoch_end = _is_epoch_boundary(iteration, train_loader_len, _has_train_loader)

    # Epoch-based validation. Skipped during sanity checks, which must obey
    # `eval_interval` strictly.
    #
    # It is ADDITIVE, matching what the field says ("Run validation at the
    # end of each epoch"): an epoch boundary adds a validation event, it does
    # not replace the step interval. Additive is also the safe direction --
    # it can only add validation events, never remove the one an arm selects
    # its checkpoint from.
    if eval_on_epoch and is_epoch_end and not is_sanity_check and epoch % eval_interval_epochs == 0:
        time_for_eval = True

    # Will this validation finish before the wall?
    #
    # The wall-clock check above runs BETWEEN iterations, and
    # validation is inside one, so a deadline landing mid-pass cannot be
    # acted on: the job is killed with no checkpoint, no marker and no
    # requeue, and the chain stops looking like an ordinary TIMEOUT. That is
    # not a corner -- `experiment_11_attention_none` records one validation
    # event at 6.4h and validation at 41% of its wall clock.
    #
    # Entry is gated only on values every rank computes identically, and the
    # decision is broadcast, because a rank that skipped while another
    # validated would deadlock on the collective save below.
    if wall_clock_budget is not None and time_for_eval and not wall_clock_yield:
        _fits = None
        if is_main_process:
            _fits = bool(
                _last_val_seconds
                and wall_clock_budget.seconds_remaining()
                < _last_val_seconds * VALIDATION_SAFETY_FACTOR
            )
        if bool(RankUtility.broadcast_object(_fits)):
            wall_clock_yield = True
            logger.info(
                f"[WallClock] Skipping validation at iteration {iteration}: the "
                f"last pass took {_last_val_seconds:.0f}s and only "
                f"{wall_clock_budget.seconds_remaining():.0f}s remain before the "
                "save margin. Yielding instead."
            )
            if logging_service:
                logging_service.log_info(
                    f"[WallClock] Validation skipped at iteration {iteration} "
                    "(would not finish before the wall); yielding."
                )

    # Validation, the best and periodic saves and the yield save all read the
    # weights this step left, which the monitor has not yet cleared, so it is
    # drained first. Every operand is rank-uniform, so every rank resolves
    # (and, on a verdict, breaks) at the same iteration.
    if (
        time_for_eval
        or wall_clock_yield
        or (checkpoint_enabled and iteration % checkpoint_interval == 0)
    ):
        _verdict = nonfinite_monitor.resolve()
        if _verdict is not None:
            diverged_at = _stop_on_divergence(
                _verdict,
                logging_service=logging_service,
                generator=pipeline.generator,
                state_after=iteration,
                losses=losses_history,
            )
            ctx.diverged_at = diverged_at
            ctx.is_epoch_end = is_epoch_end
            ctx.time_for_eval = time_for_eval
            ctx.wall_clock_yield = wall_clock_yield
            return StepOutcome.STOP
    ctx.diverged_at = diverged_at
    ctx.is_epoch_end = is_epoch_end
    ctx.time_for_eval = time_for_eval
    ctx.wall_clock_yield = wall_clock_yield
    return StepOutcome.CONTINUE


def run_validation_event(ctx: LoopContext, iteration) -> None:
    csv_file = ctx.csv_file
    epoch = ctx.epoch
    is_main_process = ctx.is_main_process
    is_sanity_check = ctx.is_sanity_check
    lifecycle = ctx.lifecycle
    logging_service = ctx.logging_service
    metrics_service = ctx.metrics_service
    output_paths = ctx.output_paths
    pipeline = ctx.pipeline
    step0 = ctx.step0
    strategy = ctx.strategy
    tb_writer = ctx.tb_writer
    validation_tally = ctx.validation_tally
    pipeline.models.get("generator").eval()
    # Schedule-free optimizers keep an averaged sequence separate from
    # the iterate the gradient is taken at. Validating without swapping
    # to it measures the wrong point in weight space -- which reads as a
    # merely-worse arm, not as a bug. Duck-typed so it also covers a
    # user-supplied schedule-free implementation.
    _set_optimizer_eval_mode(pipeline, train=False)
    lifecycle.begin_validation()
    val_metrics = _run_validation(
        pipeline,
        strategy,
        iteration,
        epoch,
        logging_service,
        output_paths,
        metrics_service=metrics_service,
        tb_writer=tb_writer,  # Pass TensorBoard writer for validation logging
        csv_file=csv_file,
    )
    lifecycle.end_validation(val_metrics)
    _epoch_end_metrics = val_metrics
    validation_tally.record(val_metrics)
    if not step0.validation_done:
        _layout = getattr(pipeline, "batch_layout_check", None)
        step0.record_validation(
            val_metrics,
            iteration=iteration,
            batch_layout=_layout.record("val") if _layout is not None else None,
        )

    # Drain the tall cascading sweep the strategy just published (#697).
    # The strategy computes, the pipeline persists: `IMetricsService`
    # declares no CSV surface, so the strategy writing this itself would
    # reach past its own interface. `_drain_cascade_rows` is a no-op for
    # every paradigm that does not run a cascade.
    _drain_cascade_rows(
        strategy,
        metrics_service,
        iteration=iteration,
        epoch=epoch,
        logging_service=logging_service,
        is_main_process=is_main_process,
    )

    # Restore train mode unless we're strictly enforcing eval mode for a sanity check
    if not is_sanity_check:
        pipeline.models.get("generator").train()
    # Swap the schedule-free optimizer back to its gradient iterate.
    # Unconditional, including under is_sanity_check: leaving the
    # optimizer in eval mode would take every subsequent gradient at the
    # averaged weights, which is a different algorithm.
    _set_optimizer_eval_mode(pipeline, train=True)
    ctx._epoch_end_metrics = _epoch_end_metrics
    ctx.val_metrics = val_metrics


def note_validation_unavailable(ctx: LoopContext, iteration) -> None:
    _validation_declared_off = ctx._validation_declared_off
    logging_service = ctx.logging_service
    if logging_service and not _validation_declared_off:
        logging_service.log_warning(
            f"[Pipeline] Skipping validation at iter {iteration}: No 'val' dataloader found in pipeline."
        )


def note_validation_skipped(ctx: LoopContext, iteration) -> None:
    logging_service = ctx.logging_service
    # Said out loud: a validation event that vanishes without a line is
    # an unexplained gap in the arm's record.
    logging_service.log_warning(
        f"[WallClock] Validation at iter {iteration} skipped -- the run is "
        "yielding at the wall clock and resumes from the checkpoint below."
    )


def record_validation_timing(ctx: LoopContext, _validation_ran, _val_started) -> None:
    _fetch_started = ctx._fetch_started
    _last_val_seconds = ctx._last_val_seconds
    if _validation_ran and _val_started is not None:
        _last_val_seconds = time.monotonic() - _val_started
        # Validation is not a training step: keep it out of the loader-wait wall.
        if _fetch_started is not None:
            _fetch_started += _last_val_seconds
    ctx._fetch_started = _fetch_started
    ctx._last_val_seconds = _last_val_seconds
