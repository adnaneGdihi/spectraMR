"""Periodic, final and best checkpoints of the training loop."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.core.rng_state import gather_rank_rng_states
from spectramr.infrastructure.checkpointing.async_writer import CheckpointWriter
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.data_checks import chain_record, settle_on_every_rank

logger = logging.getLogger(__name__)


def _checkpoint_layout(output_paths: Any) -> CheckpointLayout:
    """The run's ``checkpoints/`` directory; there is no default location (#1972, #2842)."""
    return CheckpointLayout.for_run((output_paths or {}).get("run_output_dir"))


def _finish_checkpoints(
    writer: CheckpointWriter | None, best_error: str | None, best_error_step: int = -1
) -> str | None:
    """Land every queued write and stop the writer; returns the run's best-save error.

    A fatal failure raises. A failed best write is folded into ``best_checkpoint_error``
    as the synchronous fail-soft save records it (#713); the failure at the highest
    step wins, whichever path recorded it. This also covers a wall-clock yield:
    nothing runs between the yield's ``break`` and the call, so its save lands here.
    """
    if writer is None:
        return best_error
    writer.close()
    for failure in writer.soft_failures:
        if failure.role == "best" and failure.step >= best_error_step:
            best_error, best_error_step = failure.message, failure.step
    return best_error


def save_periodic_checkpoint(ctx: LoopContext, iteration) -> None:
    _checkpoint_manifest = ctx._checkpoint_manifest
    _checkpoint_signature = ctx._checkpoint_signature
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_interval = ctx.checkpoint_interval
    checkpoint_service = ctx.checkpoint_service
    checkpoint_writer = ctx.checkpoint_writer
    config = ctx.config
    early_stopping_service = ctx.early_stopping_service
    epoch = ctx.epoch
    last_saved_step = ctx.last_saved_step
    logging_service = ctx.logging_service
    may_checkpoint = ctx.may_checkpoint
    output_paths = ctx.output_paths
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    train_loader_len = ctx.train_loader_len
    wall_clock_yield = ctx.wall_clock_yield
    # Checkpoint Saving

    # The interval and the broadcast yield are rank-uniform, so every rank can join the
    # data checks and the RNG gather here, before the writer gate a collective would hang behind.
    periodic_save_due = checkpoint_enabled and (
        iteration % checkpoint_interval == 0 or wall_clock_yield
    )
    if periodic_save_due:
        settle_on_every_rank()
    rank_rng = gather_rank_rng_states() if periodic_save_due else None
    if (
        periodic_save_due
        # rank 0 writes the shared checkpoint; collective strategies need all.
        and may_checkpoint
    ):
        # One writer, one destination, and a failed save raises: a run that cannot
        # checkpoint must stop rather than yield or train on (#1972).
        checkpoint_path = checkpoint_service.save_step(
            pipeline,
            layout=_checkpoint_layout(output_paths),
            config=config,
            strategy=strategy,
            parallel=parallel_runtime,
            early_stopping=early_stopping_service,
            reason="yield" if wall_clock_yield else "periodic",
            epoch=epoch,
            step=iteration,
            manifest=_checkpoint_manifest,
            transform_signature=_checkpoint_signature,
            writer=checkpoint_writer,
            data_position={
                "epoch": iteration // train_loader_len,
                "batch_offset": iteration % train_loader_len,
                "batches_per_epoch": train_loader_len,
            },
            rank_rng=rank_rng,
        )
        last_saved_step = iteration
        if logging_service:
            logging_service.log_info(f"Checkpoint at iter {iteration}: {checkpoint_path}")
    ctx.last_saved_step = last_saved_step


def save_final_checkpoint(ctx: LoopContext, iteration) -> None:
    _checkpoint_manifest = ctx._checkpoint_manifest
    _checkpoint_signature = ctx._checkpoint_signature
    best_checkpoint_error = ctx.best_checkpoint_error
    best_checkpoint_error_step = ctx.best_checkpoint_error_step
    best_checkpoint_path = ctx.best_checkpoint_path
    checkpoint_enabled = ctx.checkpoint_enabled
    checkpoint_service = ctx.checkpoint_service
    checkpoint_writer = ctx.checkpoint_writer
    config = ctx.config
    diverged_at = ctx.diverged_at
    early_stopping_service = ctx.early_stopping_service
    epoch = ctx.epoch
    first_iteration = ctx.first_iteration
    last_saved_step = ctx.last_saved_step
    logging_service = ctx.logging_service
    may_checkpoint = ctx.may_checkpoint
    output_paths = ctx.output_paths
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    wall_clock_yield = ctx.wall_clock_yield
    # Final checkpoint on completion, written BEFORE the best restore so it is the last
    # state (#2799) and stamped at the last iteration that ran. Not on a yield (the
    # loop saved) or a divergence (the file would read as a finished run).
    ran_a_step = iteration >= first_iteration
    # Rank-uniform, and due without a checkpoint too: the run's last batches answer for it.
    if ran_a_step and diverged_at is None:
        settle_on_every_rank()
    ctx._chain_record = chain_record(pipeline)
    final_due = (
        checkpoint_enabled
        and may_checkpoint
        and ran_a_step
        and not wall_clock_yield
        and diverged_at is None
    )
    if final_due and last_saved_step == iteration:
        # The periodic save already wrote this step's file; rewriting it is a full
        # redundant checkpoint.
        if logging_service:
            logging_service.log_info(f"final state already saved at step {iteration}")
    elif final_due:
        # Not fail-soft: a run whose final file did not land is not finished.
        checkpoint_path = checkpoint_service.save_step(
            pipeline,
            layout=_checkpoint_layout(output_paths),
            config=config,
            strategy=strategy,
            parallel=parallel_runtime,
            early_stopping=early_stopping_service,
            reason="final",
            epoch=epoch,
            step=iteration,
            manifest=_checkpoint_manifest,
            transform_signature=_checkpoint_signature,
            writer=checkpoint_writer,
        )
        if logging_service:
            logging_service.log_info(f"Final checkpoint at iter {iteration}: {checkpoint_path}")

    # Every file this run wrote is on disk before anything below reads one: the best
    # restore, the run summary's checkpoint listing and the end-of-run report.
    best_checkpoint_error = _finish_checkpoints(
        checkpoint_writer, best_checkpoint_error, best_checkpoint_error_step
    )

    # Only rank 0 holds the best path; the broadcast is also the rendezvous that makes
    # the file visible to every rank before they read it.
    best_checkpoint_path = RankUtility.broadcast_object(best_checkpoint_path)
    ctx.best_checkpoint_error = best_checkpoint_error
    ctx.best_checkpoint_path = best_checkpoint_path


def restore_best_weights(ctx: LoopContext) -> None:
    best_checkpoint_path = ctx.best_checkpoint_path
    checkpoint_service = ctx.checkpoint_service
    config = ctx.config
    parallel_runtime = ctx.parallel_runtime
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    wall_clock_yield = ctx.wall_clock_yield
    best_weights_restored: bool | None = None  # None: not requested, or a yield
    # early_stopping.restore_best_weights: the returned and exported model is the best
    # one, not the latest (pitfall #15).
    if (
        config.early_stopping
        and getattr(config.early_stopping, "restore_best_weights", False)
        and best_checkpoint_path
        # A yielded run is mid-training; the next link must get the model the loop left.
        and not wall_clock_yield
    ):
        best_weights_restored = False
        try:
            # Weights and EMA only; collective under DeepSpeed, so every rank calls it.
            checkpoint_service.best_weights(
                best_checkpoint_path, pipeline, parallel=parallel_runtime, strategy=strategy
            )
            logger.info(f"[EarlyStopping] Restored best weights from {best_checkpoint_path}")
            best_weights_restored = True
        except Exception as restore_err:
            # Not raised: the run's result and summary carry it instead (NN3).
            logger.error(
                f"[EarlyStopping] Failed to restore best weights from "
                f"{best_checkpoint_path}: {restore_err}. The returned model holds the LAST "
                "weights; run_summary.best_weights_restored is false."
            )
    ctx.best_weights_restored = best_weights_restored
