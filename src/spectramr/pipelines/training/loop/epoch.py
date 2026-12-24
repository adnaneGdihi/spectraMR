"""Opening and closing a strategy epoch."""

from __future__ import annotations

from spectramr.pipelines.training.loop.context import LoopContext


def begin_epoch(ctx: LoopContext) -> None:
    _drive_epoch_hooks = ctx._drive_epoch_hooks
    epoch = ctx.epoch
    lifecycle = ctx.lifecycle
    # Strategy lifecycle: open the epoch. Placed AFTER the loop_state
    # update above so a hook reading ``self.loop_state.epoch`` sees the
    # epoch it was just handed, and BEFORE train_step so an unfreeze taken
    # here applies to the epoch's very first gradient step. Idempotent
    # within an epoch -- the driver compares an int and returns.
    if _drive_epoch_hooks:
        lifecycle.begin_epoch(epoch)


def end_epoch(ctx: LoopContext) -> None:
    _drive_epoch_hooks = ctx._drive_epoch_hooks
    _epoch_end_metrics = ctx._epoch_end_metrics
    is_epoch_end = ctx.is_epoch_end
    lifecycle = ctx.lifecycle
    # Strategy lifecycle: close the epoch that just COMPLETED (``epoch - 1``
    # at this point -- see StrategyEpochHookDriver's module docstring for why
    # ``on_epoch_start(N + 1)`` necessarily precedes ``on_epoch_end(N)`` here).
    # Placed after the validation block so per-stage early stopping scores the
    # epoch on the boundary validation's metrics rather than on a mid-epoch
    # measurement. ``_epoch_end_metrics`` is rebound ONLY when validation
    # actually ran this iteration; a stale dict would let one epoch's numbers
    # be counted twice against a patience counter.
    if _drive_epoch_hooks and is_epoch_end:
        lifecycle.end_epoch(_epoch_end_metrics)
    _epoch_end_metrics = {}
    ctx._epoch_end_metrics = _epoch_end_metrics
