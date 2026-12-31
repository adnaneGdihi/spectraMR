"""The iteration-based training loop: stages in order, the iteration loop, the result."""

from __future__ import annotations

import time

from spectramr.core import cpu_meter
from spectramr.pipelines.training.loop.batch import fetch_batch
from spectramr.pipelines.training.loop.budget import resolve_loop_budget
from spectramr.pipelines.training.loop.cadence import open_loop_observers
from spectramr.pipelines.training.loop.checkpoint import (
    restore_best_weights,
    save_final_checkpoint,
    save_periodic_checkpoint,
)
from spectramr.pipelines.training.loop.condition_controller import (
    build_condition_controller,
    drive_condition_controller,
    note_probe_epoch,
)
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome
from spectramr.pipelines.training.loop.cpu_profile import finish_cpu_profile, start_cpu_profile
from spectramr.pipelines.training.loop.csv_file import init_metrics_csv
from spectramr.pipelines.training.loop.data_checks import settle_on_every_rank
from spectramr.pipelines.training.loop.divergence import check_divergence, check_wall_clock
from spectramr.pipelines.training.loop.early_stop import update_early_stopping
from spectramr.pipelines.training.loop.epoch import begin_epoch, end_epoch
from spectramr.pipelines.training.loop.final_metrics import write_final_metrics
from spectramr.pipelines.training.loop.finalise import (
    build_loop_result,
    close_feed,
    close_loop,
    drain_snapshots,
    run_final_calibration,
)
from spectramr.pipelines.training.loop.intervals import resolve_loop_intervals
from spectramr.pipelines.training.loop.log_row import log_train_row
from spectramr.pipelines.training.loop.loss_schedule import (
    drive_loop_state,
    drive_loss_schedule_after_validation,
)
from spectramr.pipelines.training.loop.prepare_run import build_data_iter, prepare_loaders
from spectramr.pipelines.training.loop.run_state import build_loop_state
from spectramr.pipelines.training.loop.services import build_loop_services
from spectramr.pipelines.training.loop.step import train_one_step
from spectramr.pipelines.training.loop.validation_event import (
    note_validation_skipped,
    note_validation_unavailable,
    record_validation_timing,
    resolve_eval_gate,
    run_validation_event,
)
from spectramr.pipelines.training.loop.validation_gate import check_validation_gate


def _execute_training_loop(
    strategy,
    pipeline,
    config,
    model_type,
    tb_writer=None,
    logging_service=None,
    output_paths=None,
    checkpoint_service=None,
    metrics_service=None,
    is_sanity_check=False,
    start_iteration=0,
    early_stopping_state=None,
    exit_stack=None,
    resumed_from=None,
    condition_state=None,
):
    """Iteration-based training loop.

    Args:
        start_iteration: Iteration to resume from (0 = start fresh).
        early_stopping_state: ``ResumeResult.early_stopping`` of the
            resumed checkpoint, or ``None``; restored into the early-stopping
            service so selection continues rather than restarting (#2304).
        condition_state: ``ResumeResult.condition_controller`` of the resumed
            checkpoint, or ``None``.
        exit_stack: ``ExitStack`` owned by the caller; the CSV sink and the
            async checkpoint writer register their ``close`` there so both are
            closed even when an exception unwinds the loop (the loop body has no
            ``finally``). A caller passing
            none gets no exception-path close; only ``TrainingLoop.run`` calls
            this function, and it always passes one.
    """
    ctx = LoopContext(
        strategy=strategy,
        pipeline=pipeline,
        config=config,
        model_type=model_type,
        tb_writer=tb_writer,
        logging_service=logging_service,
        output_paths=output_paths,
        checkpoint_service=checkpoint_service,
        metrics_service=metrics_service,
        is_sanity_check=is_sanity_check,
        start_iteration=start_iteration,
        early_stopping_state=early_stopping_state,
        resumed_from=resumed_from,
        exit_stack=exit_stack,
        condition_state=condition_state,
    )
    start_cpu_profile(ctx)
    resolve_loop_budget(ctx)
    resolve_loop_intervals(ctx)
    open_loop_observers(ctx)
    init_metrics_csv(ctx)
    prepare_loaders(ctx)
    check_validation_gate(ctx)
    build_condition_controller(ctx)
    build_data_iter(ctx)
    build_loop_services(ctx)
    # Likewise seed ``iteration`` so the post-loop return can report how many
    # steps actually ran (throughput) even on an empty/early-stopped loop.
    iteration = start_iteration - 1
    build_loop_state(ctx)
    pbar = ctx.pbar
    cpu_meter.set_phase("train")
    wall_clock_yield = ctx.wall_clock_yield
    try:
        for iteration in pbar:
            fetch_batch(ctx, iteration)
            if drive_loop_state(ctx, iteration) is StepOutcome.STOP:
                break
            begin_epoch(ctx)
            if train_one_step(ctx, iteration) is StepOutcome.STOP:
                break
            if check_divergence(ctx, iteration) is StepOutcome.STOP:
                break
            check_wall_clock(ctx, iteration)
            wall_clock_yield = ctx.wall_clock_yield
            log_train_row(ctx, iteration)
            if resolve_eval_gate(ctx, iteration) is StepOutcome.STOP:
                break
            wall_clock_yield = ctx.wall_clock_yield
            time_for_eval = ctx.time_for_eval

            # Execute Validation
            #
            # `not wall_clock_yield`: a validation event that starts after the yield
            # decision eats the margin reserved for writing the checkpoint. The gate
            # is on the EXECUTION, not on `time_for_eval` -- the epoch-boundary
            # branch above re-sets that flag after the interval branch computes it.
            _val_started = time.monotonic() if time_for_eval else None
            _validation_ran = False
            if pipeline.data_loaders.get("val") and time_for_eval and not wall_clock_yield:
                _validation_ran = True
                note_probe_epoch(ctx)
                with cpu_meter.phase("validation"):
                    run_validation_event(ctx, iteration)
                # Before the loss-schedule and best saves, which log a failed save and train on.
                settle_on_every_rank()
                # First: the loss schedule may write a checkpoint, which must hold this decision.
                drive_condition_controller(ctx)
                drive_loss_schedule_after_validation(ctx, iteration)
                if update_early_stopping(ctx, iteration) is StepOutcome.STOP:
                    break
            elif time_for_eval and not pipeline.data_loaders.get("val"):
                note_validation_unavailable(ctx, iteration)
            elif time_for_eval and wall_clock_yield and logging_service:
                note_validation_skipped(ctx, iteration)
            record_validation_timing(ctx, _validation_ran, _val_started)
            end_epoch(ctx)
            save_periodic_checkpoint(ctx, iteration)

            if wall_clock_yield:
                break
    finally:
        try:
            close_feed(ctx)
        finally:
            drain_snapshots(ctx)
        finish_cpu_profile(ctx)
    close_loop(ctx, iteration)
    save_final_checkpoint(ctx, iteration)
    restore_best_weights(ctx)
    write_final_metrics(ctx, iteration)
    run_final_calibration(ctx)
    return build_loop_result(ctx, iteration)
