"""Pass scores: log NMSE ratio, forgetting columns, and held-out scores kept from the controller."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.pipelines.training.validation.condition_scores import publish_condition_scores


def _strategy(sums, away=0):
    held = []
    cells = [SimpleNamespace(name=n) for n in "abc"[: len(sums) - 1]]
    controller = SimpleNamespace(
        cells=cells[: len(cells) - away],
        reported=cells,
        forgetting=lambda y, epoch: [0.2, 0.4],
        record_held_out=held.append,
    )
    probe = SimpleNamespace(
        controller=controller,
        sums=torch.tensor(sums),
        data_epoch=0,
        scores=None,
        lesions=SimpleNamespace(pass_rows=lambda shared: []),
    )
    return SimpleNamespace(_condition_probe=probe), probe, held


def _publish(strategy, split="val"):
    accum: dict = {}
    publish_condition_scores(
        strategy, SimpleNamespace(device="cpu"), split, accum, {}, {}, val_samples=4
    )
    return accum


def test_scores_and_forgetting_columns() -> None:
    strategy, probe, _ = _strategy([[1.0, 2.0, 2.0], [4.0, 2.0, 2.0], [0.0, 0.0, 0.0]])
    accum = _publish(strategy)
    assert probe.scores.split == "val"
    assert probe.scores.y == pytest.approx((math.log(0.5), math.log(2.0)))
    assert accum["val_forgetting_mean"] == pytest.approx(1.2)
    assert accum["val_forgetting_worst"] == pytest.approx(1.6)


def test_a_held_out_scanner_is_scored_by_a_test_pass_and_refused_in_a_probe_pass() -> None:
    rows = [[1.0, 2.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]
    strategy, probe, held = _strategy(rows, away=1)
    _publish(strategy, "test")
    assert held == [[pytest.approx(math.log(0.5)), 0.0]] and probe.scores.y == ()
    with pytest.raises(ValueError, match="held-out scanner"):
        _publish(strategy)
    strategy, probe, _ = _strategy([rows[0], rows[2], rows[2]], away=1)
    _publish(strategy)
    assert probe.scores.y == (pytest.approx(math.log(0.5)),)


def test_a_test_pass_is_logged_and_publishes_no_column() -> None:
    strategy, probe, held = _strategy([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert _publish(strategy, "test") == {}
    assert held == [[pytest.approx(math.log(0.5)), None]] and probe.scores.split == "test"


@pytest.mark.parametrize(
    "sums, match",
    [
        ([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "no probe item"),
        ([[1.0, 2.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 1.0]], "outside"),
        ([[0.0, 2.0, 1.0], [1.0, 2.0, 1.0], [0.0, 0.0, 0.0]], "undefined"),
    ],
)
def test_incomplete_or_stray_scores_raise(sums, match) -> None:
    strategy, _, _ = _strategy(sums)
    with pytest.raises(ValueError, match=match):
        _publish(strategy)
