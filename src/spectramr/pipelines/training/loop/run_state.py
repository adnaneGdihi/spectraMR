"""Per-run loop state: epoch, cadences, non-finite monitor, snapshot session."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.training.nonfinite_monitor import (
    NonFiniteMonitor,
    process_group_spans_ranks,
)
from spectramr.infrastructure.training.snapshot import SnapshotSession
from spectramr.infrastructure.training.strategies.lifecycle import StrategyEpochHookDriver
from spectramr.pipelines.loader_wait import LoaderWaitMonitor
from spectramr.pipelines.training.loop.cadence import (
    _set_optimizer_eval_mode,
    policy_owns_lr_scheduler,
    resolve_ema_warmup_gate,
    resolve_scheduler_cadence,
)
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.csv_rows import _CsvRowSink


def build_loop_state(ctx: LoopContext) -> None:
    _has_train_loader = ctx._has_train_loader
    config = ctx.config
    is_sanity_check = ctx.is_sanity_check
    pipeline = ctx.pipeline
    strategy = ctx.strategy
    # Gradient-accumulation + EMA cadence are INVARIANT across the
    # loop (frozen config + a strategy/step_executor built before the loop), so
    # resolve them ONCE here instead of re-``getattr``-ing every iteration.
    _gas = resolve_scheduler_cadence(strategy, config)
    # The step policy is adopted before the loop, so this is invariant too. A policy
    # that steps its own scheduler (DeepSpeed) must not be stepped a second time.
    _sched_owned_by_policy = policy_owns_lr_scheduler(strategy)
    _ema_cfg = getattr(config, "ema", None)
    _ema_update_freq = getattr(_ema_cfg, "update_frequency", 1)
    _ema_warmup = resolve_ema_warmup_gate(pipeline.ema, _ema_cfg)

    # schedulefree 1.4 builds its optimizers in eval mode and raises on a step
    # taken there, and the only other switch to train mode follows a validation.
    _set_optimizer_eval_mode(pipeline, train=True)

    # The divergence guard: the executor's per-config guard and the loop's total
    # both record into it, and it answers one step late without a host sync.
    nonfinite_monitor = NonFiniteMonitor(pipeline.device, distributed=process_group_spans_ranks())
    strategy.step_executor.nonfinite_monitor = nonfinite_monitor
    strategy.step_executor.warmup_table = strategy._weight_table

    # One snapshot session per run: it selects the steps, owns the model hooks and
    # writes every stage recorded inside a selected step (loader to model output).
    if getattr(strategy, "snapshot_session", None) is not None:
        strategy.snapshot_session.close()
    strategy.snapshot_session = SnapshotSession.build(strategy)

    # #1353: drives the strategy lifecycle contract (``on_epoch_start`` /
    # ``on_epoch_end`` / ``on_validation_start`` / ``on_validation_end``) that
    # BaseTrainingStrategy declares and real strategies override.
    lifecycle = StrategyEpochHookDriver(strategy)
    # The EPOCH pair is gated exactly as epoch-based validation is:
    #   * ``_has_train_loader`` -- ``train_loader_len`` falls back to 1 when the
    #     loader is missing/empty, which would make ``epoch == iteration`` and
    #     fire ``on_epoch_start`` every single step, while ``_is_epoch_boundary``
    #     stays permanently False and no ``on_epoch_end`` ever balances it.
    #   * ``not is_sanity_check`` -- these hooks mutate persistent strategy state
    #     (stage freezes, early-stopping patience counters). An overfit-one-batch
    #     sanity pass must not spend an arm's patience budget.
    # The VALIDATION pair is NOT gated: a sanity run really does validate, and a
    # hook that stays silent through a validation it did not prevent would be
    # lying about what the run did.
    _drive_epoch_hooks = _has_train_loader and not is_sanity_check
    # Metrics handed to ``on_epoch_end``. Rebound only by a validation that ran
    # this iteration, and cleared at the end of every iteration.
    _epoch_end_metrics: dict[str, Any] = {}

    csv_sink: _CsvRowSink | None = None
    _loader_wait = LoaderWaitMonitor()
    _fetch_started: float | None = None
    _fetch_wait = 0.0
    ctx._drive_epoch_hooks = _drive_epoch_hooks
    ctx._ema_update_freq = _ema_update_freq
    ctx._ema_warmup = _ema_warmup
    ctx._epoch_end_metrics = _epoch_end_metrics
    ctx._fetch_started = _fetch_started
    ctx._fetch_wait = _fetch_wait
    ctx._gas = _gas
    ctx._loader_wait = _loader_wait
    ctx._sched_owned_by_policy = _sched_owned_by_policy
    ctx.csv_sink = csv_sink
    ctx.lifecycle = lifecycle
    ctx.nonfinite_monitor = nonfinite_monitor
