"""An inline-objective strategy folds the declared image losses exactly when it says it does."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch

from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    mapping_batch,
)
from spectramr.infrastructure.training.strategies.engine.parts import (
    LossInputs,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.models.losses.computers.base import LossOutput
from tests.unit.infrastructure.training.strategies._inline_step import (
    inline_step,
    inline_strategy,
)
from tests.utils.weight_table_stub import weight_table

from . import _fakes as fakes


class _Folds(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"own"})
    folds_image_losses: ClassVar[bool | None] = True

    def _own_terms(self):
        return (Term("loss_own", lambda ctx: ctx.graded.pred.mean(), "own"),)

    def _step_inputs(self, step):
        batch = mapping_batch(self, step)
        return PreparedInputs(batch["input"], batch_context={"target": batch["target"]})

    def _step_prediction(self, prepared):
        return Prediction(self.env.generator(prepared.model_input))


class _FoldsNothing(_Folds):
    folds_image_losses: ClassVar[bool | None] = False


class _Undeclared(_Folds):
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()


def _never(*_a, **_k):
    raise AssertionError("an inline loss was folded a second time")


def _run(cls: type) -> dict[str, torch.Tensor]:
    losses = {"own": _never, "l2": torch.nn.MSELoss()}
    strategy = inline_strategy(cls, lambda x: 2 * x, {"own": 2.0, "l2": 0.5}, losses=losses)
    return inline_step(
        strategy, {"input": torch.ones(1, 1, 2, 2), "target": torch.zeros(1, 1, 2, 2)}
    )


@pytest.mark.parametrize(("cls", "folded"), [(_Folds, 0.5 * 4.0), (_FoldsNothing, 0.0)])
def test_the_declaration_decides_the_fold(cls: type, folded: float) -> None:
    losses = _run(cls)
    assert losses["loss_own"].item() == 2.0  # logged raw, weighed by the table
    assert losses["g_total_loss"].item() == pytest.approx(2.0 * 2.0 + folded)
    assert ("loss_l2" in losses) is (folded > 0)


def test_a_term_that_would_also_be_folded_raises() -> None:
    with pytest.raises(ValueError, match="does not list them in inline_losses"):
        _run(_Undeclared)


def test_a_bare_tensor_is_not_a_mapping_batch() -> None:
    strategy = SimpleNamespace(_resolve_legacy_batch=lambda batch, extras: batch)
    with pytest.raises(ValueError, match="mapping batch"):
        mapping_batch(strategy, fakes.step())


class _OwnWeight(_FoldsNothing):
    def _own_terms(self):
        return (Term("loss_own", lambda ctx: ctx.graded.pred.mean(), 0.0),)


@pytest.mark.parametrize("cls", [_FoldsNothing, _OwnWeight], ids=["warm-up", "own-weight-0"])
def test_a_term_held_at_zero_is_logged_and_keeps_the_total_differentiable(cls: type) -> None:
    strategy = inline_strategy(cls, lambda x: 2 * x)
    strategy._loss_weight_table = weight_table({"own": 2.0}, window=5, gated=["own"])
    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    losses = inline_step(strategy, {"input": x, "target": torch.zeros(1, 1, 2, 2)})
    assert losses["loss_own"].item() == 2.0 and losses["g_total_loss"].item() == 0.0
    losses["g_total_loss"].backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


class _Ungraded(_Folds):
    def _step_pair(self, step, prepared, prediction):
        return LossInputs(prediction.output, None)


class _OptionalTarget(_Ungraded):
    target_is_optional: ClassVar[bool] = True


def test_a_declared_loss_without_a_target_raises_unless_the_target_is_optional() -> None:
    with pytest.raises(ValueError, match="no target"):
        _run(_Ungraded)
    losses = _run(_OptionalTarget)
    assert losses["g_total_loss"].item() == pytest.approx(2.0 * 2.0)
    assert "loss_l2" not in losses


class _OnTheBase(InlineObjectiveMixin, BaseTrainingStrategy):
    _step_inputs = _Folds._step_inputs


def test_a_strategy_outside_the_reconstruction_family_runs_the_same_step() -> None:
    strategy = inline_strategy(_OnTheBase, lambda x: 2 * x, {"l1": 0.5})
    losses = inline_step(
        strategy, {"input": torch.ones(1, 1, 2, 2), "target": torch.zeros(1, 1, 2, 2)}
    )
    assert losses["g_total_loss"].item() == pytest.approx(1.0)
    assert strategy._last_target.sum() == 0


def test_a_strategy_may_grade_the_declared_losses_with_its_own_computer() -> None:
    class _Computer(_FoldsNothing):
        def _own_terms(self):
            return ()

        def _step_computer(self, terms):
            return self.loss_computer, self.env.losses

    computer = fakes.Computer([])
    strategy = inline_strategy(_Computer, lambda x: 2 * x, losses={"l1": object()})
    strategy.loss_computer = computer
    inline_step(strategy, {"input": torch.ones(1, 1, 2, 2), "target": torch.zeros(1, 1, 2, 2)})
    assert list(computer.seen[2]) == ["l1"]


def test_the_source_role_losses_grade_the_translation_against_its_source(monkeypatch) -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.engine import inline_objective as mod

    seen: list[Any] = []
    monkeypatch.setattr(
        mod, "unpaired_source_terms", lambda *a: seen.append(a) or (torch.tensor(2.0), {"c": a[1]})
    )
    strategy = SimpleNamespace(_weight_table=weight_table({}), loop_state=None)
    pred, source = torch.ones(1), torch.zeros(1)
    out = mod.SourceRoleLosses(strategy).compute(pred, source, epoch=0, iteration=0)
    assert out.total == 2 and out.components == {"c": pred} and seen[0][2] is source

    monkeypatch.setattr(mod, "unpaired_source_terms", lambda *a: (None, {}))
    assert mod.SourceRoleLosses(strategy).compute(pred, source).total == 0


def test_a_scaled_total_logs_and_adds_the_scaled_value() -> None:
    from spectramr.infrastructure.training.strategies.engine.inline_objective import NamedTotal
    from tests.utils.weight_table_stub import weighted_computer

    computer = weighted_computer()
    computer.compute = lambda **_: LossOutput(total=torch.tensor(3.0), components={"l1": 1.0})
    out = NamedTotal(computer, "recon", 2.0).compute(torch.ones(1), torch.ones(1))
    assert out.total == 6 and out.components == {"l1": 1.0, "recon": 6}


def test_an_objective_computer_runs_the_objective_and_weighs_from_the_arms_table() -> None:
    from spectramr.infrastructure.training.strategies.engine.inline_objective import (
        ObjectiveComputer,
    )

    strategy = SimpleNamespace(_weight_table=weight_table({"l1": 0.5}), config=None)
    computer = ObjectiveComputer(
        strategy, lambda pred, target, **_: LossOutput(total=pred + target, components={})
    )
    assert computer.compute(torch.ones(1), torch.ones(1), epoch=0).total == 2
    assert computer.applied_weight("l1", epoch=0, iteration=0) == 0.5
