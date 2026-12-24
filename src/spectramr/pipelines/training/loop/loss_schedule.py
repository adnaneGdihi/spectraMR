"""Loss-schedule decisions before a step and after validation, and the checkpoint they request."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.infrastructure.checkpointing.async_writer import (
    CheckpointWriteError,
    CheckpointWriter,
)
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.pipelines.training.loop.checkpoint import _checkpoint_layout
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome
from spectramr.pipelines.training.loop.data_checks import settle_on_every_rank
from spectramr.pipelines.training.loop.divergence import _stop_on_divergence

logger = logging.getLogger(__name__)


def drive_loop_state(ctx: LoopContext, iteration) -> StepOutcome | None:
    _checkpoint_signature = ctx._checkpoint_signature
    _checkpoint_manifest = ctx._checkpoint_manifest
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_service = ctx.checkpoint_service
    checkpoint_writer = ctx.checkpoint_writer
    config = ctx.config
    diverged_at = ctx.diverged_at
    early_stopping_service = ctx.early_stopping_service
    epoch = ctx.epoch
    is_main_process = ctx.is_main_process
    logging_service = ctx.logging_service
    loss_schedule_controller = ctx.loss_schedule_controller
    losses_history = ctx.losses_history
    may_checkpoint = ctx.may_checkpoint
    nonfinite_monitor = ctx.nonfinite_monitor
    output_paths = ctx.output_paths
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    # Update logging service SSOT state
    if logging_service:
        logging_service.set_step(iteration)
        logging_service.set_epoch(epoch)

    # Advance the strategy's live-iteration seam. ``env.step`` is
    # frozen at 0 (TrainingEnvironment is frozen=True), so strategies read
    # ``self.loop_state.iteration`` for step-gated logic (e.g. the diffusion
    # curriculum diagnostic). Set here, before train_step, so the value the
    # strategy reads matches the ``iteration=`` it is also passed.
    loop_state = getattr(strategy, "loop_state", None)
    if loop_state is not None:
        loop_state.iteration = iteration
        loop_state.epoch = epoch
        loop_state.final_iteration = ctx.max_iterations
        # Loss-schedule: resolve clock curriculum (iteration/epoch triggers +
        # active ramps) into the per-step override map the loss computer reads.
        if loss_schedule_controller is not None:
            # DDP: rank 0 owns the schedule decision and broadcasts it so every
            # rank applies identical weights. This matters because loss_plateau
            # reads the per-rank training loss, so independent per-rank
            # evaluation could diverge; broadcasting rank 0's decision keeps all
            # ranks in lockstep. No-op on the single-process path. The map is
            # then published to the loss computer for EVERY paradigm via the
            # base-strategy seam, before train_step consumes it this iteration.
            if is_main_process:
                _ls_decision = {
                    "overrides": loss_schedule_controller.on_iteration(iteration, epoch),
                    "checkpoint": loss_schedule_controller.consume_checkpoint_request(iteration),
                }
            else:
                _ls_decision = None
            _ls_decision = RankUtility.broadcast_object(_ls_decision)
            loop_state.loss_weight_overrides = _ls_decision["overrides"]
            strategy.sync_scheduled_loss_weights()
            # Snapshot the pre-change model (throttled by the user-set
            # checkpoint_min_interval, decided in the controller).
            # `may_checkpoint`, NOT `is_main_process`: this builds a
            # checkpoint like every other site, so under FSDP/DeepSpeed it is
            # a COLLECTIVE and every rank must enter it or the job hangs.
            # The previous step is still unread by the monitor, so every rank
            # resolves it first; the gate here is rank-uniform.
            if _ls_decision["checkpoint"] and checkpoint_enabled:
                _verdict = nonfinite_monitor.resolve()
                if _verdict is not None:
                    diverged_at = _stop_on_divergence(
                        _verdict,
                        logging_service=logging_service,
                        generator=pipeline.generator,
                        state_after=iteration - 1,
                        losses=losses_history,
                    )
                    ctx.diverged_at = diverged_at
                    ctx.loop_state = loop_state
                    return StepOutcome.STOP
                settle_on_every_rank()
            if _ls_decision["checkpoint"] and checkpoint_enabled and may_checkpoint:
                _save_loss_schedule_checkpoint(
                    checkpoint_service=checkpoint_service,
                    config=config,
                    pipeline=pipeline,
                    strategy=strategy,
                    output_paths=output_paths,
                    epoch=epoch,
                    iteration=iteration,
                    logging_service=logging_service,
                    parallel_runtime=parallel_runtime,
                    early_stopping_service=early_stopping_service,
                    checkpoint_writer=checkpoint_writer,
                    transform_signature=_checkpoint_signature,
                    manifest=_checkpoint_manifest,
                )
    ctx.diverged_at = diverged_at
    ctx.loop_state = loop_state
    return StepOutcome.CONTINUE


def drive_loss_schedule_after_validation(ctx: LoopContext, iteration) -> None:
    _checkpoint_signature = ctx._checkpoint_signature
    _checkpoint_manifest = ctx._checkpoint_manifest
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_service = ctx.checkpoint_service
    checkpoint_writer = ctx.checkpoint_writer
    config = ctx.config
    early_stopping_service = ctx.early_stopping_service
    epoch = ctx.epoch
    is_main_process = ctx.is_main_process
    logging_service = ctx.logging_service
    loop_state = ctx.loop_state
    loss_schedule_controller = ctx.loss_schedule_controller
    losses_history = ctx.losses_history
    may_checkpoint = ctx.may_checkpoint
    output_paths = ctx.output_paths
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    val_metrics = ctx.val_metrics
    # Loss-schedule: metric/loss plateau + threshold triggers and any
    # post-change monitoring windows (these only have a metric to read at
    # validation cadence). Updates the override map the computer reads.
    if loss_schedule_controller is not None and loop_state is not None:
        # DDP: rank 0 decides + broadcasts (val_metrics is already
        # all-reduced and identical across ranks, but losses_history for
        # loss_plateau is per-rank, so we keep the SAME single-decision
        # path as on_iteration). No-op single-process.
        if is_main_process:
            _ls_decision = {
                "overrides": loss_schedule_controller.on_validation(
                    iteration, epoch, val_metrics, losses_history
                ),
                "checkpoint": loss_schedule_controller.consume_checkpoint_request(iteration),
            }
        else:
            _ls_decision = None
        _ls_decision = RankUtility.broadcast_object(_ls_decision)
        loop_state.loss_weight_overrides = _ls_decision["overrides"]
        strategy.sync_scheduled_loss_weights()
        # Snapshot before a plateau/threshold-triggered change proceeds to
        # the next iteration (throttled by checkpoint_min_interval).
        # `may_checkpoint`, NOT `is_main_process` -- see the sibling site
        # above: a rank-0-gated collective hangs the job.
        if _ls_decision["checkpoint"] and checkpoint_enabled and may_checkpoint:
            _save_loss_schedule_checkpoint(
                checkpoint_service=checkpoint_service,
                config=config,
                pipeline=pipeline,
                strategy=strategy,
                output_paths=output_paths,
                epoch=epoch,
                iteration=iteration,
                logging_service=logging_service,
                parallel_runtime=parallel_runtime,
                early_stopping_service=early_stopping_service,
                checkpoint_writer=checkpoint_writer,
                transform_signature=_checkpoint_signature,
                manifest=_checkpoint_manifest,
            )


def _save_loss_schedule_checkpoint(
    *,
    checkpoint_service: Any,
    config: Any,
    pipeline: Any,
    strategy: Any,
    output_paths: Any,
    epoch: int,
    iteration: int,
    logging_service: Any,
    parallel_runtime: Any = None,
    early_stopping_service: Any = None,
    checkpoint_writer: CheckpointWriter | None = None,
    transform_signature: str,
    manifest: Any,
) -> None:
    """Snapshot the model when a loss-schedule trigger changes a loss weight.

    Saved through the same store as every other save, so
    the pre-change state is recoverable. Whether and how often to save (the
    user-configured throttle) is decided by the controller before this is called;
    this only performs the I/O — it holds no interval logic. Fail-soft: a save
    error is logged, not raised, so a transient FS issue never aborts training.

    ``parallel_runtime`` is not optional in spirit: without it the store
    resolves the DEFAULT checkpoint adapter, so an FSDP save writes rank 0's
    local SHARD and a DeepSpeed save writes no native artifact at all. It keeps a
    ``None`` default only because the single-process path has no runtime to pass.
    """
    try:
        checkpoint_service.save_step(
            pipeline,
            layout=_checkpoint_layout(output_paths),
            config=config,
            strategy=strategy,
            parallel=parallel_runtime,
            early_stopping=early_stopping_service,
            reason="loss_schedule",
            epoch=epoch,
            step=iteration,
            transform_signature=transform_signature,
            manifest=manifest,
            writer=checkpoint_writer,
        )
        if logging_service:
            logging_service.log_info(
                f"[loss_schedule] checkpoint saved before weight change at iter {iteration}"
            )
    except CheckpointWriteError:
        raise  # an earlier periodic/final write failed; that one is not fail-soft
    except Exception as ckpt_err:  # fail-soft: never abort training on a save error
        logger.warning(
            f"[loss_schedule] checkpoint-on-change save failed at iter {iteration}: {ckpt_err}"
        )
