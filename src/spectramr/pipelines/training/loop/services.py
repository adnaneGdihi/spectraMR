"""Services the loop drives: progress bar, early stopping, checkpoint writer, lifecycle."""

from __future__ import annotations

import logging
from pathlib import Path

from spectramr.core.wall_clock import resolve_check_interval, resolve_wall_clock_budget
from spectramr.data.chain.signature import compute_infer_signature
from spectramr.infrastructure.checkpointing.async_writer import CheckpointWriter
from spectramr.infrastructure.checkpointing.frozen_guard import inherit_frozen
from spectramr.infrastructure.checkpointing.manifest_build import build_manifest, stamp_data_split
from spectramr.infrastructure.checkpointing.parents import stamp_parents
from spectramr.infrastructure.logging.progress import make_progress
from spectramr.infrastructure.training.step0_trace import Step0Recorder
from spectramr.pipelines.training.loop.checkpoint import _checkpoint_layout
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.theta_session import build_theta_session

logger = logging.getLogger(__name__)


def build_loop_services(ctx: LoopContext) -> None:
    checkpoint_service = ctx.checkpoint_service
    config = ctx.config
    early_stopping_state = ctx.early_stopping_state
    exit_stack = ctx.exit_stack
    is_main_process = ctx.is_main_process
    log_interval = ctx.log_interval
    logging_service = ctx.logging_service
    max_iterations = ctx.max_iterations
    output_paths = ctx.output_paths
    pipeline = ctx.pipeline
    resumed_from = ctx.resumed_from
    start_iteration = ctx.start_iteration
    strategy = ctx.strategy
    tb_writer = ctx.tb_writer
    train_loader_len = ctx.train_loader_len
    # The loop is `range(start_iteration + 1, max_iterations + 1)`, so the first
    # iteration is NOT 1 on a resumed run. Bound once here because the logging
    # gate compares against it on every step.
    first_iteration = start_iteration + 1
    # Observe-only record of the first completed iteration and validation pass.
    step0 = Step0Recorder(
        Path(output_paths["run_output_dir"])
        if output_paths and output_paths.get("run_output_dir")
        else None,
        write=is_main_process,
        start_iteration=start_iteration,
    )
    pbar = make_progress(
        range(first_iteration, max_iterations + 1), config.logging, desc="Training"
    )

    # Wall-clock budget, resolved BEFORE the first step so a malformed or
    # already-expired one fails at startup rather than after hours of GPU.
    wall_clock_budget = resolve_wall_clock_budget()
    wall_clock_yield = False
    # Set by the divergence guard; a run that stopped on a non-finite loss must
    # not return success, or run_summary.json reports a corrupted model as green.
    diverged_at: int | None = None
    # Its OWN cadence, capped independently of `log_interval`: 65 corpus arms
    # declare `logging.intervals.log: 5000`, which at ~1s a step would inspect
    # the deadline every ~83 min against a 900s margin -- the job dies before
    # the check fires, on exactly the long arms this is for. Reading the clock
    # is a vDSO call, not a device sync, so non-negotiable 9 does not bear on
    # how often it happens.
    _wall_clock_every = resolve_check_interval(log_interval)
    # Duration of the most recent validation pass, used to decide whether the
    # next one fits before the wall. None until one has been measured; the
    # first pass therefore runs unguarded, which is safe because it happens
    # early in the run, far from any deadline.
    _last_val_seconds: float | None = None
    if start_iteration > 0 and logging_service:
        logging_service.log_info(f"[Resume] Training resumes from iteration {start_iteration + 1}")

    # Initialize Early Stopping Service
    early_stopping_service = None
    if config.early_stopping and config.early_stopping.enabled:
        try:
            from spectramr.infrastructure.services.early_stopping import (
                EarlyStoppingService,
            )

            early_stopping_service = EarlyStoppingService(config.early_stopping)
            if early_stopping_state is not None:
                early_stopping_service.load_state_dict(early_stopping_state)

            if logging_service:
                monitor = config.early_stopping.metric
                patience = config.early_stopping.patience
                logging_service.log_info(
                    f"Early Stopping Enabled: monitor={monitor}, patience={patience}"
                )
        except ImportError:
            logger.warning("[Pipeline] Warning: Could not import EarlyStoppingService")

    # A run resumed after early stopping fired trains nothing: should_stop() is
    # otherwise read only after a validation, one window too late.
    if early_stopping_service is not None and early_stopping_service.should_stop():
        message = (
            f"[EarlyStopping] The run already early-stopped at step {start_iteration}; "
            "nothing is trained."
        )
        (logging_service.log_info if logging_service else logger.info)(message)
        pbar.close()
        pbar = make_progress((), config.logging, desc="Training")

    # Initialize the loss-schedule controller (dynamic loss-term weights:
    # clock curriculum + plateau triggers + post-change metric monitoring).
    # Gated on ``loss_schedule.enabled``; absent/disabled => no controller and
    # the loop never touches ``loop_state.loss_weight_overrides`` (stays empty =>
    # static-config behavior). See infrastructure/training/loss_schedule_controller.py.
    loss_schedule_controller = None
    if config.loss_schedule and config.loss_schedule.enabled:
        from spectramr.infrastructure.training.loss_schedule_controller import (
            LossScheduleController,
        )

        loss_schedule_controller = LossScheduleController(
            config.loss_schedule,
            loss_config=config,
            # Resume seeding (M4): pre-fire clock triggers already past so a
            # resumed run continues the curriculum rather than replaying it.
            start_iteration=start_iteration,
            start_epoch=start_iteration // train_loader_len,
        )
        if logging_service:
            logging_service.log_info(
                f"Loss schedule enabled: {len(config.loss_schedule.rules)} rule(s)"
            )

    # Path of the best checkpoint saved during early stopping, so
    # early_stopping.restore_best_weights can be honored after the loop (pitfall 15).
    best_checkpoint_path = None
    # Why the LAST failure and not a list: a best-save that fails once usually
    # fails every time (permissions, disk, a collective mismatch), so a list is
    # the same string N times. What a reader needs is "did this run fail to write
    # its best checkpoint, and why" (#713).
    best_checkpoint_error: str | None = None
    best_checkpoint_error_step = -1

    # Metrics history
    losses_history = {}

    # Sanity-check (overfit-single-batch) verdict traces. Populated ONLY in
    # sanity mode so the normal training loop pays no GPU-sync cost. A
    # correctly-wired model memorises one batch; these traces let us assert
    # the loss actually collapses (and, when tracked, the k-space phase
    # metric improves — the experiment_11 "DC blob" failure mode).
    sanity_loss_trace: list[float] = []
    sanity_phase_trace: list[float] = []

    checkpoint_enabled = config.checkpoint.enabled
    checkpoint_interval = config.checkpoint.save_interval
    # Step of the last periodic/yield save. Set exactly where the save is entered, so
    # every rank that enters the collective records the same value.
    last_saved_step: int | None = None
    # One writer per run. ``_finish_checkpoints`` closes it on the normal path and
    # raises a fatal write failure; the caller's exit stack closes it quietly when an
    # exception unwinds the loop, so the in-flight write lands, the thread stops, and
    # the real exception is not replaced. After a normal close the callback is a no-op.
    checkpoint_writer = CheckpointWriter() if config.checkpoint.async_write else None
    if checkpoint_writer is not None and exit_stack is not None:
        exit_stack.callback(checkpoint_writer.close, raise_fatal=False)
    if checkpoint_enabled and checkpoint_service is None:
        raise ValueError(
            "checkpoint.enabled is true but no checkpoint store was injected; "
            "resolve ICheckpointService from the container (bootstrap registers it)."
        )
    # The run's provenance record, built once and stamped on every checkpoint (rule 26).
    _checkpoint_manifest = build_manifest(config) if checkpoint_enabled else None
    _checkpoint_manifest = stamp_data_split(
        _checkpoint_manifest, getattr(pipeline, "data_split", None)
    )
    # A warm-started child verifies its physics against the parent's stamped checksums.
    _checkpoint_manifest = inherit_frozen(
        _checkpoint_manifest,
        config.model.checkpoint_path,
        allow_override=config.model.allow_frozen_physics_override,
    )
    # Parents (fine-tune source, resumed file) are hashed here once, never per save.
    _checkpoint_manifest = stamp_parents(
        _checkpoint_manifest, finetune=config.model.checkpoint_path, resumed=resumed_from
    )
    # The val chain's signature, stamped on every checkpoint; infer's strict parity gate reads it.
    _checkpoint_signature = compute_infer_signature(config)
    # Resolved once, so a run with nowhere to write fails here, not at its first save.
    if checkpoint_enabled:
        try:
            _checkpoint_layout(output_paths)
        except ValueError as exc:
            raise ValueError(
                "checkpoint.enabled is true but the loop has no run directory "
                "(output_paths['run_output_dir']); pass one, or set checkpoint.enabled: false."
            ) from exc

    if wall_clock_budget:
        # A yield that cannot save is just a crash with extra steps, and it
        # would requeue forever making no progress.
        if not checkpoint_enabled:
            raise RuntimeError(
                "A wall-clock budget is declared but checkpointing is off "
                f"(checkpoint.enabled={checkpoint_enabled}). The run would yield "
                "at the wall, save nothing, requeue, and repeat forever. Enable "
                "checkpointing, or set NO_WALL_CLOCK=1 to train to the wall."
            )
        if logging_service:
            logging_service.log_info(
                f"[WallClock] Yielding in "
                f"{wall_clock_budget.seconds_remaining() / 3600:.2f}h "
                f"({wall_clock_budget.margin_s:.0f}s reserved for the final save; "
                f"checked every {_wall_clock_every} steps)."
            )

    # Initialize epoch *before* the loop so the post-loop final-checkpoint
    # block has a defined value even when the loop body never runs (e.g.
    # resume where start_iteration >= max_iterations).
    epoch = start_iteration // train_loader_len
    # The declared theta prior's draws and epoch log; None when the arm declares no prior.
    _run_dir = output_paths.get("run_output_dir") if output_paths and is_main_process else None
    theta_session = build_theta_session(
        config,
        strategy,
        steps_per_epoch=train_loader_len,
        out_dir=Path(_run_dir) if _run_dir else None,
        tb_writer=tb_writer,
    )
    if theta_session is not None and exit_stack is not None:
        exit_stack.callback(theta_session.finish)
    ctx._checkpoint_manifest = _checkpoint_manifest
    ctx._checkpoint_signature = _checkpoint_signature
    ctx._last_val_seconds = _last_val_seconds
    ctx._wall_clock_every = _wall_clock_every
    ctx.best_checkpoint_error = best_checkpoint_error
    ctx.best_checkpoint_error_step = best_checkpoint_error_step
    ctx.best_checkpoint_path = best_checkpoint_path
    ctx.checkpoint_enabled = checkpoint_enabled
    ctx.checkpoint_interval = checkpoint_interval
    ctx.checkpoint_writer = checkpoint_writer
    ctx.diverged_at = diverged_at
    ctx.early_stopping_service = early_stopping_service
    ctx.epoch = epoch
    ctx.first_iteration = first_iteration
    ctx.last_saved_step = last_saved_step
    ctx.loss_schedule_controller = loss_schedule_controller
    ctx.losses_history = losses_history
    ctx.pbar = pbar
    ctx.sanity_loss_trace = sanity_loss_trace
    ctx.sanity_phase_trace = sanity_phase_trace
    ctx.step0 = step0
    ctx.theta_session = theta_session
    ctx.wall_clock_budget = wall_clock_budget
    ctx.wall_clock_yield = wall_clock_yield
