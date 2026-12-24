"""Early stopping and best-checkpoint selection after a validation event."""

from __future__ import annotations

import logging
import math

from spectramr.infrastructure.checkpointing.async_writer import CheckpointWriteError
from spectramr.infrastructure.services.metric_keys import early_stop_monitor_candidates
from spectramr.pipelines.training.loop.checkpoint import _checkpoint_layout
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome
from spectramr.pipelines.training.loop.monitor_errors import (
    _monitor_not_applicable_reason,
    _unresolvable_monitor_error,
)

logger = logging.getLogger(__name__)


def update_early_stopping(ctx: LoopContext, iteration) -> StepOutcome | None:
    _checkpoint_manifest = ctx._checkpoint_manifest
    _checkpoint_signature = ctx._checkpoint_signature
    best_checkpoint_error = ctx.best_checkpoint_error
    best_checkpoint_error_step = ctx.best_checkpoint_error_step
    best_checkpoint_path = ctx.best_checkpoint_path
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_service = ctx.checkpoint_service
    checkpoint_writer = ctx.checkpoint_writer
    config = ctx.config
    consecutive_nonfinite_monitor = ctx.consecutive_nonfinite_monitor
    early_stopping_service = ctx.early_stopping_service
    epoch = ctx.epoch
    logging_service = ctx.logging_service
    may_checkpoint = ctx.may_checkpoint
    output_paths = ctx.output_paths
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    val_metrics = ctx.val_metrics
    # Early Stopping Integration (must be inside the if-branch where val_metrics is defined)
    if early_stopping_service:
        monitor_key = early_stopping_service.monitor  # e.g. "val_psnr"
        # YAMLs name the monitor ``val_*`` but the validator returns
        # unprefixed names (``psnr``, ``ssim``), so the candidates
        # below alias the two.
        resolved_monitor_key: str | None = None
        # Ordered candidate keys for the configured monitor. The
        # alias rules (val_-prefix, loss-key aliases incl. the
        # val_mse min-mode proxy; no rung suffix is added or stripped) are
        # extracted into a pure, unit-tested helper,
        # ``early_stop_monitor_candidates``.
        candidates = early_stop_monitor_candidates(monitor_key)
        for cand in candidates:
            if cand in val_metrics:
                resolved_monitor_key = cand
                break
        if resolved_monitor_key is not None:
            monitor_key = resolved_monitor_key  # used below for save_best
            monitor_value = float(val_metrics[monitor_key])
            early_stopping_service.update(monitor_value, iteration)
            if resolved_monitor_key != early_stopping_service.monitor and logging_service:  # noqa: SIM102
                # Once-per-run note so the user sees which key was actually used.
                if not getattr(early_stopping_service, "_alias_notice_emitted", False):
                    logging_service.log_info(
                        f"[EarlyStopping] monitor='{early_stopping_service.monitor}' "
                        f"resolved to val_metrics key '{resolved_monitor_key}' "
                        f"(via F-EARLYSTOP-FUZZY alias)."
                    )
                    early_stopping_service._alias_notice_emitted = True

            # A non-finite monitor value is not an improvement (#181).
            # ``EarlyStoppingService.update`` returns EARLY on non-finite,
            # leaving ``wait_count`` at its PRIOR value -- so if the previous
            # check improved, ``wait_count == 0`` still holds and this block
            # would overwrite the best checkpoint with a NaN score.
            monitor_is_finite = math.isfinite(monitor_value)
            if not monitor_is_finite and logging_service:
                logging_service.log_warning(
                    f"[EarlyStopping] monitor '{monitor_key}' is "
                    f"{monitor_value} at iter {iteration}: not counted as an "
                    "improvement, and the best checkpoint is left untouched."
                )

            # ...and a monitor that is non-finite EVERY time costs both
            # mechanisms, exactly as an unresolvable key does (#178). The
            # branch above disarms `save_best`; `EarlyStoppingService.update`
            # returns early on non-finite, so `wait_count` never moves and
            # the stop can never fire either. The run then burns its full
            # budget and exits 0 with no best checkpoint, which is the
            # #178 failure entered through a VALUE instead of a key.
            #
            # #178 can raise on the first event because keys are stable.
            # Values are not, so a transient NaN must be tolerated. The
            # threshold is `patience` -- the run's own declared tolerance
            # for "no progress", so no new knob is invented: had these
            # values been finite and merely bad, early stopping would have
            # stopped the run by now. Instead it is frozen.
            if monitor_is_finite:
                consecutive_nonfinite_monitor = 0
            else:
                consecutive_nonfinite_monitor += 1
                patience = getattr(early_stopping_service, "patience", 0) or 0
                if (
                    early_stopping_service.enabled
                    and patience > 0
                    and consecutive_nonfinite_monitor >= patience
                ):
                    na_reason = _monitor_not_applicable_reason(strategy, monitor_key)
                    raise RuntimeError(
                        f"Early-stopping monitor '{monitor_key}' has been "
                        f"non-finite for {consecutive_nonfinite_monitor} "
                        f"consecutive validation events (patience="
                        f"{patience}), most recently {monitor_value} at "
                        f"iteration {iteration}.\n"
                        f"  {na_reason}\n"
                        "Both selection mechanisms are dead in this state: "
                        "no best checkpoint can be written and early "
                        "stopping can never trigger, so continuing would "
                        "burn the remaining budget for a run that cannot "
                        "produce a selected model.\n"
                        "  available: "
                        f"{sorted(k for k, v in val_metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v)))}"
                    )

            # Save best checkpoint when metric improves (wait_count resets to 0)
            if (
                early_stopping_service.wait_count == 0
                and checkpoint_enabled
                # rank 0 writes the best checkpoint -- but FSDP/DeepSpeed need every
                # rank here, or rank 0 deadlocks in the gather.
                and may_checkpoint
                and monitor_is_finite
            ):
                try:
                    best_path = checkpoint_service.save_best(
                        pipeline,
                        layout=_checkpoint_layout(output_paths),
                        config=config,
                        strategy=strategy,
                        parallel=parallel_runtime,
                        early_stopping=early_stopping_service,
                        epoch=epoch,
                        step=iteration,
                        metric_name=monitor_key,
                        metric_value=val_metrics[monitor_key],
                        manifest=_checkpoint_manifest,
                        transform_signature=_checkpoint_signature,
                        writer=checkpoint_writer,
                    )
                    best_checkpoint_path = str(best_path)
                    if logging_service:
                        logging_service.log_info(
                            f"[EarlyStopping] Best checkpoint saved at iter {iteration}: "
                            f"{monitor_key}={val_metrics[monitor_key]:.6f} → {best_path}"
                        )
                except CheckpointWriteError:
                    raise  # an earlier periodic write failed; not this best save
                except Exception as best_err:
                    # Recorded, not just logged (#713). A failed best-save
                    # leaves the run reporting success with no
                    # best file, and a warning in a log nobody
                    # re-reads is indistinguishable from "the metric never
                    # improved". Stamped into run_summary so the absence is
                    # attributable after the fact.
                    best_checkpoint_error = (
                        f"iter {iteration}: {type(best_err).__name__}: {best_err}"
                    )
                    best_checkpoint_error_step = iteration
                    logger.warning(f"[EarlyStopping] Failed to save best checkpoint: {best_err}")

            if early_stopping_service.should_stop():
                logger.info(
                    f"[EarlyStopping] Triggered at iteration {iteration}. Stopping training."
                )
                if logging_service:
                    logging_service.log_info(f"Early Stopping triggered at iter {iteration}")
                ctx.best_checkpoint_error = best_checkpoint_error
                ctx.best_checkpoint_error_step = best_checkpoint_error_step
                ctx.best_checkpoint_path = best_checkpoint_path
                ctx.consecutive_nonfinite_monitor = consecutive_nonfinite_monitor
                return StepOutcome.STOP
        else:
            # FATAL, not a warning (#178). An unresolvable monitor costs
            # BOTH mechanisms at once: early stopping never fires (the run
            # burns its full budget -- ~23 h of GPU on the arms this was
            # found on) and the best checkpoint is never written, because
            # the save_best block above lives inside the resolved branch.
            # Neither failure is visible in any artifact: the run exits 0,
            # `success: true`, with a warning in a log nobody re-reads.
            #
            # This fires on the FIRST validation event, so the cost of a
            # typo'd monitor is one validation pass rather than the whole
            # budget. Validation-metric keys are stable across events, so
            # there is nothing to wait for -- a key absent now is absent
            # for the rest of the run.
            # The message is built in `_unresolvable_monitor_error`,
            # which decides whether the monitor is genuinely absent or
            # whether validation FAILED and left only its sentinel behind.
            # Fatal either way, for the #178 reason above; only the
            # ATTRIBUTION differs, and getting it wrong sent the user to
            # edit a correct YAML.
            raise RuntimeError(
                _unresolvable_monitor_error(early_stopping_service.monitor, val_metrics, iteration)
            )
    ctx.best_checkpoint_error = best_checkpoint_error
    ctx.best_checkpoint_error_step = best_checkpoint_error_step
    ctx.best_checkpoint_path = best_checkpoint_path
    ctx.consecutive_nonfinite_monitor = consecutive_nonfinite_monitor
    return StepOutcome.CONTINUE
