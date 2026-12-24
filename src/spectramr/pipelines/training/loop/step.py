"""One training step: batch preparation, strategy step, schedulers and EMA."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import BatchAdapter, TrainingBatch, reject_targetless_samples
from spectramr.data.collation.device_lift import lift_on_device
from spectramr.domain.exceptions import ModelDivergenceError
from spectramr.infrastructure.training.nonfinite_monitor import NonFiniteVerdict
from spectramr.pipelines.training.gates import (
    _resync_scheduler_base_lrs,
    _should_step_schedulers,
    ema_should_update,
)
from spectramr.pipelines.training.loop.context import LoopContext, StepOutcome
from spectramr.pipelines.training.loop.divergence import _stop_on_divergence

logger = logging.getLogger(__name__)


def train_one_step(ctx: LoopContext, iteration) -> StepOutcome | None:
    _ema_update_freq = ctx._ema_update_freq
    _ema_warmup = ctx._ema_warmup
    _gas = ctx._gas
    _sched_owned_by_policy = ctx._sched_owned_by_policy
    batch = ctx.batch
    batch_axes = ctx.batch_axes
    config = ctx.config
    diverged_at = ctx.diverged_at
    epoch = ctx.epoch
    grad_conflict = ctx.grad_conflict
    grad_norms = ctx.grad_norms
    logging_service = ctx.logging_service
    losses_history = ctx.losses_history
    model_type = ctx.model_type
    nonfinite_monitor = ctx.nonfinite_monitor
    pipeline = ctx.pipeline
    scaler = ctx.scaler
    start_iteration = ctx.start_iteration
    step0 = ctx.step0
    strategy = ctx.strategy
    tb_writer = ctx.tb_writer
    theta_session = ctx.theta_session
    try:
        # The collated batch as the feed delivered it, before the conversion drops the container.
        layout_check = getattr(pipeline, "batch_layout_check", None)
        if layout_check is not None and not step0.train_done:
            layout_check.observe("train", batch)
        if not isinstance(batch, TrainingBatch):
            # Convert dict/other to TrainingBatch
            if isinstance(batch, dict):
                batch = BatchAdapter.from_dict(batch, axes=batch_axes)
            else:
                raise TypeError(
                    f"The training loop was handed a batch of type {type(batch).__name__}; "
                    "expected a dict or a TrainingBatch."
                )
        reject_targetless_samples(batch, strategy=type(strategy).__name__)
        # The feed delivered the batch on the device (device_feed.open_feed).
        batch = lift_on_device(batch)

        # The snapshot spans both calls: the forward runs inside the closures
        # ``train_step`` returns, which ``execute_step`` invokes.
        _snapshots = strategy.snapshot_session
        _step0_scope = (
            nullcontext()
            if step0.train_done
            else step0.observe_train_step(
                strategy=strategy,
                pipeline=pipeline,
                config=config,
                iteration=iteration,
                start_iteration=start_iteration,
            )
        )
        with (
            _snapshots.step("train", iteration, batch) if _snapshots else nullcontext(),
            _step0_scope,
            grad_conflict.step(iteration, tb_writer) if grad_conflict else nullcontext(),
            theta_session.step(iteration, epoch) if theta_session else nullcontext(),
        ):
            if grad_norms is not None:
                grad_norms.before_step(iteration, pipeline.models.get("generator"))
            step_configs = strategy.train_step(
                batch,
                epoch,
                iteration=iteration,
                batch_data=batch,
                scaler=scaler,
            )
            result = strategy.step_executor.execute_step(
                step_configs,
                epoch,
                global_step=iteration,
                model_type=model_type,
                clip_and_log_fn=getattr(strategy, "_clip_and_log_gradients", None),
            )
            if grad_norms is not None:
                grad_norms.after_step(iteration, pipeline.models.get("generator"), tb_writer)

        # Step LR schedulers on the optimizer cadence; _should_step_schedulers skips the
        # first iterations to avoid PyTorch's "step before optimizer.step()" warning.
        # ``_gas`` is hoisted above the loop (invariant).
        if (
            pipeline.schedulers
            and not _sched_owned_by_policy
            and _should_step_schedulers(iteration, start_iteration, _gas)
        ):
            for sched_name, sched in pipeline.schedulers.items():
                try:
                    if hasattr(sched, "step"):
                        # Re-sync base_lrs with the optimizer's param_groups
                        # first: a strategy may have added a group after the
                        # scheduler was built, which would otherwise make
                        # step() zip mismatched lengths and raise (F7d).
                        _resync_scheduler_base_lrs(sched)
                        sched.step()
                except Exception as sched_err:
                    # RAISE, do not warn. A scheduler that cannot step will
                    # fail on EVERY iteration, so the warning is emitted
                    # thousands of times into a log nobody reads while the
                    # run trains at a constant LR -- exactly the "late-stage
                    # oscillation" this block was added to fix, silently
                    # reintroduced. The arm declared a schedule; a run that
                    # cannot honour it is not the experiment that was asked
                    # for, and its provenance would claim otherwise.
                    raise RuntimeError(
                        f"Scheduler step failed for {sched_name!r} at iteration "
                        f"{iteration}: {sched_err}. The declared LR schedule "
                        "cannot be honoured, so this run would train at a "
                        "constant learning rate while reporting the schedule "
                        "in its provenance."
                    ) from sched_err

        # Update the EMA shadow weights every ema.update_frequency steps
        # (N=1 -> every step).
        if pipeline.ema is not None:  # noqa: SIM102
            # EMA cadence (_ema_update_freq / _ema_warmup) hoisted above the
            # loop (frozen config → invariant).
            if ema_should_update(iteration, _ema_update_freq, _ema_warmup, _gas):
                # Unwrap: the shadow is key-matched against the bare module, and a
                # prefixed live model would blend nothing (#2172). Under FSDP2 the
                # shadow is sharded like the generator, so the blend is shard-local.
                # A failure raises: a warning here left EMA silently frozen while
                # validation kept grading it as EMA.
                pipeline.ema.update(unwrap_model(pipeline.generator))

        # Fetch extra metric components (PSNR, SSIM, component losses)
        if hasattr(strategy, "get_last_metrics"):
            result.update(strategy.get_last_metrics())
        if not step0.train_done:
            step0.finish_train_step(
                result, batch_layout=layout_check.record("train") if layout_check else None
            )

        # Standardize Result - Keep as tensors to avoid GPU sync
        if isinstance(result, torch.Tensor):
            current_losses = {"g_total_loss": result.detach()}
        elif isinstance(result, dict):
            current_losses = {
                k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in result.items()
            }
        else:
            current_losses = {}

        losses_history = current_losses

    except Exception as e:
        # A NaN step writes NaN weights, and the next step can fail on them
        # (every loss component dropped as non-finite) before end_step reads
        # the flag. The unread verdict is the cause, so it outranks the
        # error. resolve() enters no collective, and under DDP the NaN
        # gradients were all-reduced, so every rank fails here together.
        _verdict = nonfinite_monitor.resolve()
        if _verdict is not None:
            logger.warning(
                "Training step %d failed after non-finite step %d; reporting "
                "the divergence instead: %s",
                iteration,
                _verdict.iteration,
                e,
            )
            # The failing step may have applied part of its update.
            diverged_at = _stop_on_divergence(
                _verdict,
                logging_service=logging_service,
                generator=pipeline.generator,
                state_after=iteration - 1,
                losses=losses_history,
            )
            ctx.batch = batch
            ctx.diverged_at = diverged_at
            ctx.losses_history = losses_history
            return StepOutcome.STOP
        if isinstance(e, ModelDivergenceError):
            # Raised only where every rank raises together (e.g. the DeepSpeed fp32
            # gradient check), so it takes the same stop as a monitor verdict.
            diverged_at = _stop_on_divergence(
                NonFiniteVerdict(iteration, (f"{type(e).__name__}: {e}",), on_peer_rank=False),
                logging_service=logging_service,
                generator=pipeline.generator,
                state_after=iteration - 1,
            )
            ctx.batch = batch
            ctx.diverged_at = diverged_at
            ctx.losses_history = losses_history
            return StepOutcome.STOP
        if logging_service:
            logging_service.log_error(f"Training Step Failed at iter {iteration}: {e}")
        else:
            logger.error(f"[Pipeline] Training Step Failed at iter {iteration}: {e}")
        logger.error("Training Step Failed", exc_info=True)
        raise
    ctx.batch = batch
    ctx.diverged_at = diverged_at
    ctx.losses_history = losses_history
    return StepOutcome.CONTINUE
