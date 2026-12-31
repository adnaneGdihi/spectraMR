"""The state every stage of the training loop reads and writes, and what a stage tells the orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepOutcome(Enum):
    """What a loop stage tells the orchestrator: keep going, or leave the iteration loop."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass(slots=True)
class LoopContext:
    """Every name that crosses a stage boundary of ``_execute_training_loop``."""

    strategy: Any
    pipeline: Any
    config: Any
    model_type: Any
    tb_writer: Any = None
    logging_service: Any = None
    output_paths: Any = None
    checkpoint_service: Any = None
    metrics_service: Any = None
    is_sanity_check: Any = False
    start_iteration: Any = 0
    early_stopping_state: Any = None
    resumed_from: Any = None
    exit_stack: Any = None
    theta_session: Any = None
    condition_state: Any = None
    _checkpoint_manifest: Any = field(init=False)
    _checkpoint_signature: Any = field(init=False)
    _drive_epoch_hooks: Any = field(init=False)
    _ema_update_freq: Any = field(init=False)
    _ema_warmup: Any = field(init=False)
    _epoch_end_metrics: Any = field(init=False)
    _fetch_started: Any = field(init=False)
    _fetch_wait: Any = field(init=False)
    _feed_depth: Any = field(init=False)
    _feed_depths: Any = field(init=False)
    _chain_record: Any = field(init=False)
    _gas: Any = field(init=False)
    _has_train_loader: Any = field(init=False)
    _last_val_seconds: Any = field(init=False)
    _loader_wait: Any = field(init=False)
    _sched_owned_by_policy: Any = field(init=False)
    _validation_declared_off: Any = field(init=False)
    _wall_clock_every: Any = field(init=False)
    batch: Any = field(init=False)
    batch_axes: Any = field(init=False)
    best_checkpoint_error: Any = field(init=False)
    best_checkpoint_error_step: Any = field(init=False)
    best_checkpoint_path: Any = field(init=False)
    best_metrics: Any = field(init=False)
    best_weights_restored: Any = field(init=False)
    budget_source: Any = field(init=False)
    checkpoint_enabled: Any = field(init=False)
    checkpoint_interval: Any = field(init=False)
    checkpoint_writer: Any = field(init=False)
    condition_controller: Any = field(init=False)
    consecutive_nonfinite_monitor: Any = field(init=False)
    csv_discarded_keys_warned: Any = field(init=False)
    csv_empty_lr_warned: Any = field(init=False)
    csv_fieldnames: Any = field(init=False)
    csv_file: Any = field(init=False)
    csv_sink: Any = field(init=False)
    data_epoch: Any = field(init=False)
    data_iter: Any = field(init=False)
    declared_max_iterations: Any = field(init=False)
    diverged_at: Any = field(init=False)
    early_stopping_service: Any = field(init=False)
    epoch: Any = field(init=False)
    eval_interval: Any = field(init=False)
    eval_interval_epochs: Any = field(init=False)
    eval_on_epoch: Any = field(init=False)
    final_loss: Any = field(init=False)
    snapshot_write_failures: int | None = field(init=False, default=None)
    cpu_profile: dict[str, Any] | None = field(init=False, default=None)
    first_iteration: Any = field(init=False)
    grad_conflict: Any = field(init=False)
    grad_norms: Any = field(init=False)
    is_epoch_end: Any = field(init=False)
    is_first_iteration: Any = field(init=False)
    is_last_iteration: Any = field(init=False)
    is_main_process: Any = field(init=False)
    last_saved_step: Any = field(init=False)
    lifecycle: Any = field(init=False)
    log_interval: Any = field(init=False)
    loop_state: Any = field(init=False)
    loss_row_every: Any = field(init=False)
    loss_schedule_controller: Any = field(init=False)
    losses_history: Any = field(init=False)
    max_iterations: Any = field(init=False)
    may_checkpoint: Any = field(init=False)
    nonfinite_monitor: Any = field(init=False)
    parallel_runtime: Any = field(init=False)
    pbar: Any = field(init=False)
    sanity_loss_trace: Any = field(init=False)
    sanity_phase_trace: Any = field(init=False)
    scaler: Any = field(init=False)
    step0: Any = field(init=False)
    time_for_eval: Any = field(init=False)
    train_loader: Any = field(init=False)
    train_loader_len: Any = field(init=False)
    val_metrics: Any = field(init=False)
    validation_tally: Any = field(init=False)
    wall_clock_budget: Any = field(init=False)
    wall_clock_yield: Any = field(init=False)
