"""An exception inside the loop body still drains the pending snapshot writes."""

from __future__ import annotations

import pytest

from spectramr.pipelines.training.loop import execute


def _stub_setup(monkeypatch, order: list[str]) -> None:
    for name in (
        "resolve_loop_budget",
        "resolve_loop_intervals",
        "open_loop_observers",
        "init_metrics_csv",
        "prepare_loaders",
        "check_validation_gate",
        "build_data_iter",
        "build_loop_services",
        "build_condition_controller",
        "note_probe_epoch",
        "drive_condition_controller",
    ):
        monkeypatch.setattr(execute, name, lambda ctx: None)

    def _state(ctx) -> None:
        ctx.pbar = range(3)
        ctx.wall_clock_yield = False

    monkeypatch.setattr(execute, "build_loop_state", _state)
    for name in ("start_cpu_profile", "finish_cpu_profile"):
        monkeypatch.setattr(execute, name, lambda ctx: None)
    monkeypatch.setattr(execute, "close_feed", lambda ctx: order.append("feed"))
    monkeypatch.setattr(execute, "drain_snapshots", lambda ctx: order.append("drain"))
    monkeypatch.setattr(execute, "close_loop", lambda ctx, it: order.append("close"))


def test_exception_in_loop_body_still_drains_snapshots(monkeypatch) -> None:
    order: list[str] = []
    _stub_setup(monkeypatch, order)

    def _boom(ctx, iteration):
        raise RuntimeError("step failed")

    monkeypatch.setattr(execute, "fetch_batch", _boom)
    with pytest.raises(RuntimeError, match="step failed"):
        execute._execute_training_loop(None, None, None, "m")
    assert order == ["feed", "drain"]


def test_drain_runs_before_the_loop_is_closed(monkeypatch) -> None:
    order: list[str] = []
    _stub_setup(monkeypatch, order)
    monkeypatch.setattr(execute, "fetch_batch", lambda ctx, it: None)
    monkeypatch.setattr(execute, "drive_loop_state", lambda ctx, it: execute.StepOutcome.STOP)
    for name in ("save_final_checkpoint", "restore_best_weights", "write_final_metrics"):
        monkeypatch.setattr(execute, name, lambda ctx, it=None: None)
    monkeypatch.setattr(execute, "run_final_calibration", lambda ctx: None)
    monkeypatch.setattr(execute, "build_loop_result", lambda ctx, it: {"success": True})
    result = execute._execute_training_loop(None, None, None, "m")
    assert result == {"success": True}
    assert order == ["feed", "drain", "close"]


def test_the_data_checks_are_settled_between_validation_and_the_best_save(monkeypatch) -> None:
    """The best and loss-schedule saves log a failed save and train on, so a bad batch must stop
    the run before them."""
    from types import SimpleNamespace

    order: list[str] = []
    _stub_setup(monkeypatch, order)
    for name in ("fetch_batch", "check_wall_clock", "log_train_row"):
        monkeypatch.setattr(execute, name, lambda ctx, it: None)
    monkeypatch.setattr(execute, "begin_epoch", lambda ctx: None)
    for name in ("drive_loop_state", "train_one_step", "check_divergence"):
        monkeypatch.setattr(execute, name, lambda ctx, it: None)
    monkeypatch.setattr(
        execute, "resolve_eval_gate", lambda ctx, it: setattr(ctx, "time_for_eval", True)
    )
    monkeypatch.setattr(execute, "run_validation_event", lambda ctx, it: order.append("validate"))
    monkeypatch.setattr(
        execute, "drive_loss_schedule_after_validation", lambda ctx, it: order.append("save")
    )

    def bad() -> None:
        order.append("settle")
        raise ValueError("NaN in batch")

    monkeypatch.setattr(execute, "settle_on_every_rank", bad)
    pipeline = SimpleNamespace(data_loaders={"val": [1]})
    with pytest.raises(ValueError, match="NaN in batch"):
        execute._execute_training_loop(None, pipeline, None, "m")
    assert order == ["validate", "settle", "feed", "drain"]
