"""Closing the loop and building its result."""

from __future__ import annotations

import logging

from spectramr.pipelines.training.best_metrics import _extract_es_best_iter
from spectramr.pipelines.training.calibration import _maybe_run_calibration
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.divergence import _final_loss_scalar, _stop_on_divergence
from spectramr.pipelines.training.sanity import _evaluate_sanity_overfit
from spectramr.pipelines.validation_evidence import validation_failure_reason

logger = logging.getLogger(__name__)


def drain_snapshots(ctx: LoopContext) -> None:
    """Wait for the background snapshot writes; runs in a ``finally`` so an exception keeps them."""
    snapshots = getattr(ctx.strategy, "snapshot_session", None)
    if snapshots is None:
        return
    snapshots.drain()
    failures = snapshots.background.failures
    ctx.snapshot_write_failures = failures
    if failures:
        logger.warning("[snapshot] %d trace write(s) failed this run", failures)


def close_feed(ctx: LoopContext) -> None:
    """End the training feed, its thread and the batches ahead, so the device memory they hold is
    free for the final save and metrics; a patch queue ends with it. The sanity check fed one
    batch, and the run that follows it goes on with the queue."""
    ctx.data_iter.close()
    queue = getattr(ctx.train_loader, "dataset", None)
    if not ctx.is_sanity_check and getattr(queue, "_plane_pops_patches", False):
        queue.close()


def close_loop(ctx: LoopContext, iteration) -> None:
    csv_sink = ctx.csv_sink
    diverged_at = ctx.diverged_at
    logging_service = ctx.logging_service
    losses_history = ctx.losses_history
    nonfinite_monitor = ctx.nonfinite_monitor
    pipeline = ctx.pipeline
    # Loop exit drains the last step, so a NaN in the final iteration still marks
    # the run diverged and suppresses the final save. TrainingLoop.run detaches
    # the monitor from the executor on every exit.
    if diverged_at is None:
        _verdict = nonfinite_monitor.resolve()
        if _verdict is not None:
            diverged_at = _stop_on_divergence(
                _verdict,
                logging_service=logging_service,
                generator=pipeline.generator,
                state_after=iteration,
                losses=losses_history,
            )
    final_loss = _final_loss_scalar(losses_history)

    # Closed before anything below reads the CSV (best-metrics summary, reporting).
    if csv_sink is not None:
        csv_sink.close()
    ctx.diverged_at = diverged_at
    ctx.final_loss = final_loss


def run_final_calibration(ctx: LoopContext) -> None:
    diverged_at = ctx.diverged_at
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    output_paths = ctx.output_paths
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    wall_clock_yield = ctx.wall_clock_yield
    # Post-training certification hook: conformal / calibration strategies
    # compute their certificate (coverage_at_alpha, exchangeability p-value)
    # AFTER the reconstructor is trained. No-op for every other strategy.
    #
    # `not wall_clock_yield`: a certificate computed from a half-trained
    # reconstructor is a certificate for a model that will not exist by the end
    # of the chain -- and this runs inside the save margin, so on a yield it
    # eats the time reserved for getting out cleanly.
    if not is_sanity_check and not wall_clock_yield and diverged_at is None:
        _maybe_run_calibration(strategy, pipeline, output_paths, logging_service)


def build_loop_result(ctx: LoopContext, iteration) -> None:
    _loader_wait = ctx._loader_wait
    best_metrics = ctx.best_metrics
    best_weights_restored = ctx.best_weights_restored
    diverged_at = ctx.diverged_at
    early_stopping_service = ctx.early_stopping_service
    final_loss = ctx.final_loss
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    sanity_loss_trace = ctx.sanity_loss_trace
    sanity_phase_trace = ctx.sanity_phase_trace
    start_iteration = ctx.start_iteration
    validation_tally = ctx.validation_tally
    wall_clock_yield = ctx.wall_clock_yield
    # Run-wide counters every outcome reports, built once so no branch can drop one.
    run_fields = {
        **validation_tally.as_result_fields(),
        **_loader_wait.as_result_fields(),
        # The applied feed depths: a default resolves to 0 off CUDA (resolve_feed_depth).
        **({"device_feed": ctx._feed_depths} if getattr(ctx, "_feed_depths", None) else {}),
        **({"cpu_profile": ctx.cpu_profile} if ctx.cpu_profile is not None else {}),
        # Where each loader's transforms ran, and how many batches the device refused.
        **({"transform_chain": record} if (record := getattr(ctx, "_chain_record", None)) else {}),
        **(
            {"snapshot_write_failures": ctx.snapshot_write_failures}
            if ctx.snapshot_write_failures is not None
            else {}
        ),
    }
    # Checked before the sanity verdict, which reads only a trace and could
    # still pass on a run that went non-finite.
    if diverged_at is not None:
        return {
            "success": False,
            "error": (
                f"Training diverged at iteration {diverged_at}: the loss became "
                "non-finite and the loop stopped to protect the weights."
            ),
            "diverged_at_iteration": diverged_at,
            "sanity_check": is_sanity_check,
            "wall_clock_yield": False,
            "resume_from_iteration": None,
            "final_loss": final_loss,
            "training_time": "N/A",
            "iterations_completed": max(0, iteration - start_iteration + 1),
            "best_metrics": best_metrics,
            **run_fields,
        }

    # Training completed, but a validation that measured nothing has not
    # validated it; this outranks the sanity verdict for the same reason.
    validation_failure = validation_failure_reason(validation_tally)
    if validation_failure is not None:
        if logging_service:
            logging_service.log_error(validation_failure)
        return {
            "success": False,
            "error": validation_failure,
            "sanity_check": is_sanity_check,
            # Never a yield: requeueing would resume a run judged unvalidated.
            "wall_clock_yield": False,
            "resume_from_iteration": None,
            "final_loss": final_loss,
            "training_time": "N/A",
            "iterations_completed": max(0, iteration - start_iteration + 1),
            "best_metrics": best_metrics,
            **run_fields,
        }

    # Sanity-check verdict: a green "success" is only honest if the model
    # actually learned. Overfitting one batch MUST collapse the loss; if it
    # plateaus the model cannot fit the target (broken gradient/loss/wiring,
    # or an architecturally unlearnable target such as k-space phase — the
    # experiment_11 "DC blob"). Return success=False so main.py's fail-fast
    # (and the smoke gate) catch it instead of a misleading pass.
    if is_sanity_check:
        passed, report = _evaluate_sanity_overfit(sanity_loss_trace, sanity_phase_trace)
        if logging_service:
            logging_service.log_info(
                f"🧪 [SANITY VERDICT] {'PASS' if passed else 'FAIL'}: {report}"
            )
        return {
            "success": bool(passed),
            "sanity_check": True,
            "sanity_report": report,
            "final_loss": report.get("final_loss", final_loss),
            "training_time": "N/A",  # overwritten by run_training_pipeline
            "iterations_completed": max(0, iteration - start_iteration + 1),
            # `train.py` reads this for run_summary.json (#481). Empty rather than
            # absent: a sanity check is too short to have a meaningful best.
            "best_metrics": best_metrics,
            **run_fields,
            **({} if passed else {"error": report.get("reason", "sanity overfit failed")}),
        }

    return {
        "success": True,
        # A yielded run succeeded at what it was asked to do and is NOT finished.
        # Callers that treat `success` as "training is done" would archive a run
        # that is half-trained, so the distinction is a key, not a log line.
        "wall_clock_yield": wall_clock_yield,
        "resume_from_iteration": iteration if wall_clock_yield else None,
        "final_loss": final_loss,
        "training_time": "N/A",  # overwritten by run_training_pipeline with real wall-clock
        "iterations_completed": max(0, iteration - start_iteration + 1),
        # `train.py` reads this for `run_summary.best_metrics` (#481).
        "best_metrics": best_metrics,
        "best_weights_restored": best_weights_restored,
        "best_iteration": _extract_es_best_iter(early_stopping_service),
        **run_fields,
    }
