from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.terms import (
    PredictionTerm,
    Term,
    ValueTerm,
    graded_loss,
    shared_parts,
)

from . import _fakes as fakes


def test_prediction_term_is_preweighted_and_reads_the_graded_prediction() -> None:
    term = PredictionTerm("loss_x", lambda x: x.sum(), 0.5)
    ctx = SimpleNamespace(graded=SimpleNamespace(pred=torch.ones(3)))

    assert term.weight_key is None and term.own_weight == 1.0
    assert term.compute(ctx).item() == 1.5
    assert term.reported
    assert not PredictionTerm("loss_x", lambda x: x.sum(), 0.0).reported


def _run(*terms):
    return fakes.engine([], terms=terms).run(fakes.step()).losses


def test_a_weighted_term_is_logged_raw_and_added_weighted() -> None:
    base = _run()["g_total_loss"]
    losses = _run(Term("penalty", lambda ctx: ctx.graded.pred.sum(), 0.25))
    assert losses["penalty"].item() == 8.0
    assert losses["g_total_loss"].item() == base.item() + 2.0
    assert not losses["penalty"].requires_grad


def test_a_weighted_term_at_zero_is_neither_computed_nor_logged() -> None:
    assert "penalty" not in _run(Term("penalty", lambda ctx: 1 / 0, 0.0))


def test_a_monitor_term_is_logged_and_never_added() -> None:
    base = _run()["g_total_loss"]
    losses = _run(Term("fraction", lambda ctx: ctx.graded.pred.sum(), None))
    assert losses["fraction"].item() == 8.0
    assert losses["g_total_loss"].item() == base.item()


def test_a_monitor_term_may_not_overwrite_a_recorded_column() -> None:
    with pytest.raises(ValueError, match="overwrite"):
        _run(Term("l1", lambda ctx: ctx.graded.pred.sum(), None))


@pytest.mark.parametrize("term", [PredictionTerm, ValueTerm])
def test_a_term_with_no_coefficient_logs_zero_without_being_computed(term) -> None:
    losses = _run(term("penalty", lambda _: 1 / 0, 0.0))
    assert losses["penalty"].item() == 0.0


def test_shared_parts_runs_its_loss_once_per_step() -> None:
    seen = []

    def loss(ctx):
        seen.append(ctx)
        return {"a": ctx.graded.pred.sum(), "b": 2 * ctx.graded.pred.sum()}

    part = shared_parts(loss)
    terms = (Term("a", part("a"), 1.0), Term("b", part("b"), 1.0))
    losses = _run(*terms)
    assert (losses["a"].item(), losses["b"].item()) == (8.0, 16.0)
    assert len(seen) == 1
    _run(*terms)
    assert len(seen) == 2 and seen[0] is not seen[1]


def test_a_term_that_grades_a_pair_raises_without_a_target() -> None:
    step = fakes.step()
    x = step.input_batch
    ctx = StepContext(step, PreparedInputs(x), Prediction(x), LossInputs(x, None))
    with pytest.raises(ValueError, match="no target"):
        graded_loss("l1")(ctx)
