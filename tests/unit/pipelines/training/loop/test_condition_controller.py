"""The controller under the real training loop, on the ``condition_items`` route."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spectramr.pipelines.training.loop.condition_controller import build_condition_controller
from tests.fixtures.condition_items import ProbeItems, ScheduledItems, run_condition
from tests.fixtures.tiny_cpu_run import step_losses


def _records(out, kind):
    rows = (out / "condition_schedule.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, rows) if r["record"] == kind]


def _run(out, **kwargs) -> None:
    result = run_condition(out, controller="adaptive", **kwargs)
    assert result["success"], result


def test_workers_and_resume_give_the_same_schedule_and_losses(tmp_path) -> None:
    _run(tmp_path / "full", iterations=15)
    _run(tmp_path / "workers", iterations=15, workers=2)
    _run(tmp_path / "cut", iterations=8)
    _run(tmp_path / "cut", iterations=15, resume=True)
    full = tmp_path / "full"
    epochs = _records(full, "epoch")
    assert len(epochs) >= 5 and len(_records(full, "decision")) == 5
    for other in ("workers", "cut"):
        out = tmp_path / other
        assert step_losses(out) == step_losses(full)
        assert _records(out, "epoch") == epochs
        assert _records(out, "decision") == _records(full, "decision")


def _ctx(dataset, config, **extra):
    return SimpleNamespace(
        config=SimpleNamespace(condition_controller=config),
        train_loader=SimpleNamespace(dataset=dataset),
        condition_state=None,
        **extra,
    )


def test_the_block_and_the_dataset_must_agree() -> None:
    with pytest.raises(ValueError, match="declare a condition_controller"):
        build_condition_controller(_ctx(ScheduledItems(), None))
    with pytest.raises(ValueError, match="lacks"):
        build_condition_controller(_ctx(ProbeItems(), SimpleNamespace(type="uniform")))


def test_adaptive_needs_a_validation_every_two_epochs() -> None:
    ctx = _ctx(
        ScheduledItems(),
        SimpleNamespace(type="adaptive"),
        pipeline=SimpleNamespace(data_loaders={"val": object()}),
        train_loader_len=3,
        eval_interval=7,
        eval_on_epoch=False,
        eval_interval_epochs=1,
    )
    with pytest.raises(ValueError, match="every two epochs"):
        build_condition_controller(ctx)
