"""Schedules, decisions, stages, forgetting and resume of the condition controllers."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.condition_controller import ConditionControllerConfigSchema
from spectramr.core.condition_schedule import Cell
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.condition_controller import ProbeScores
from spectramr.infrastructure.training.condition_registry import create_condition_controller

CELLS = [Cell(f"{a}/healthy", a, p, "n") for a in ("brain", "knee") for p in ("t1w", "t2w")]


def _make(kind: str = "adaptive", digest: str = "d", items: int = 40, **knobs):
    return create_condition_controller(
        ConditionControllerConfigSchema(type=kind, **knobs),
        cells=CELLS,
        train_patients=6,
        epoch_items=items,
        evaluation_digest=digest,
        plan=SeedPlan(master=3),
    )


def _scores(epoch: int, split: str = "val") -> ProbeScores:
    return ProbeScores(split, (0.0, -0.3 * epoch, 0.0, 1.0))


def _run(controller, first: int, last: int) -> None:
    for epoch in range(first, last):
        controller.plan_epoch(epoch)
        controller.apply(controller.decide(_scores(epoch), epoch))


def test_a_held_out_score_is_refused() -> None:
    controller = _make()
    with pytest.raises(ValueError, match="no longer held out"):
        controller.decide(_scores(0, "test"), 0)
    assert controller.history == []


def test_a_non_finite_score_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        _make().decide(ProbeScores("val", (0.0, float("nan"), 0.0, 0.0)), 0)


def test_adaptive_favours_the_moving_cell_and_uniform_does_not() -> None:
    adaptive, uniform = (
        _make(k, cell_cap=1.0, retention_share=0.0) for k in ("adaptive", "uniform")
    )
    for controller in (adaptive, uniform):
        _run(controller, 0, 4)
    counts = adaptive.plan_epoch(4)[:, 0].bincount(minlength=4).tolist()
    assert counts[1] == max(counts) > 20 and min(counts) >= 2
    assert uniform.plan_epoch(4)[:, 0].bincount(minlength=4).tolist() == [10] * 4


def test_an_epoch_without_a_new_decision_uses_the_latest_earlier_one() -> None:
    controller = _make(cell_cap=1.0, retention_share=0.0)
    _run(controller, 0, 3)
    assert controller.plan_epoch(6)[:, 0].bincount(minlength=4)[1] > 20


def test_a_decision_for_an_epoch_already_drawn_is_refused() -> None:
    controller = _make()
    decision = controller.decide(_scores(0), 0)
    controller.plan_epoch(1)
    with pytest.raises(RuntimeError, match="too late"):
        controller.apply(decision)


def test_resume_regenerates_the_same_schedule() -> None:
    whole, first = _make(), _make()
    _run(whole, 0, 6)
    _run(first, 0, 3)
    resumed = _make()
    resumed.load_state_dict(first.state_dict())
    _run(resumed, 3, 6)
    for epoch in range(3, 7):
        assert resumed.plan_epoch(epoch).equal(whole.plan_epoch(epoch))


def test_resume_refuses_another_evaluation_set_or_controller() -> None:
    state = _make().state_dict()
    with pytest.raises(ValueError, match="evaluation_digest"):
        _make(digest="other").load_state_dict(state)
    with pytest.raises(ValueError, match="config"):
        _make("uniform").load_state_dict(state)


def test_stages_introduce_anatomies_and_forgetting_counts_from_introduction() -> None:
    stages = [{"from_epoch": 0, "anatomies": ["brain"]}, {"from_epoch": 2, "anatomies": ["knee"]}]
    controller = _make(stages=stages, retention_share=0.25)
    assert set(controller.plan_epoch(0)[:, 0].tolist()) == {0, 1}
    assert controller.introduced(2) == [0, 1, 2, 3]
    controller.apply(controller.decide(ProbeScores("val", (-1.0, -1.0, -9.0, -9.0)), 0))
    # knee was probed at -9 before its introduction; that is transfer, not a best to forget from
    assert controller.forgetting([-0.5, -2.0, 0.0, 0.0], 2) == [0.5, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="stages names"):
        _make(stages=[{"from_epoch": 0, "anatomies": ["liver"]}])


def test_the_log_records_config_epochs_and_held_out(tmp_path) -> None:
    import json

    controller = create_condition_controller(
        ConditionControllerConfigSchema(type="uniform"),
        cells=CELLS,
        train_patients=2,
        epoch_items=4,
        evaluation_digest="d",
        plan=SeedPlan(master=0),
        log_path=tmp_path / "s.jsonl",
    )
    controller.plan_epoch(0)
    controller.record_held_out([0.1, None, 0.2, 0.3])
    rows = [json.loads(line) for line in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert [r["record"] for r in rows] == ["run", "epoch", "held_out"]
    assert rows[0]["simulated"] and len(rows[2]["y"]) == 3 and controller.history == []
    assert "scanners" not in rows[2]


def test_a_held_out_scanner_is_logged_apart_and_changes_no_decision(tmp_path) -> None:
    import json

    away = [Cell("brain/healthy", "brain", p, "away") for p in ("t1w", "t2w")]
    plain, watched = (
        create_condition_controller(
            ConditionControllerConfigSchema(type="adaptive"),
            cells=CELLS, train_patients=6, epoch_items=40, evaluation_digest="d",
            plan=SeedPlan(master=3), log_path=tmp_path / name, heldout_cells=cells,
        )
        for name, cells in (("plain", ()), ("watched", away))
    )  # fmt: skip
    _run(plain, 0, 3)
    _run(watched, 0, 3)
    watched.record_held_out([0.0, 0.2, None, 0.4, -1.0, -2.0])
    assert watched.state_dict() == plain.state_dict()
    assert watched.plan_epoch(3).equal(plain.plan_epoch(3))
    rows = [json.loads(line) for line in (tmp_path / "watched").read_text().splitlines()]
    (scanners,) = [row["scanners"] for row in rows if row["record"] == "held_out"]
    assert scanners["away"] == {"y": -1.5, "cells": 2, "held_out": True}
    assert scanners["n"] == {"y": pytest.approx(0.2), "cells": 3, "held_out": False}
