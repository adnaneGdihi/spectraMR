"""``target_role_computer`` folds only the ``role: target`` image entries."""

from types import SimpleNamespace

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.edm_training_strategy import (
    EDMTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.target_role_fold import target_role_computer


def test_only_target_role_entries_are_declared() -> None:
    entries = [
        SimpleNamespace(name="l1", weight=1.0, enabled=True, role="target"),
        SimpleNamespace(name="l2", weight=1.0, enabled=True, role="source"),
    ]
    strat = object.__new__(EDMTrainingStrategy)
    strat.loop_state = LoopState()
    strat.config = SimpleNamespace(losses=SimpleNamespace(image_losses=entries))
    strat.env = SimpleNamespace(losses={"l1": object(), "l2": object(), "ssim": object()})

    _, declared = target_role_computer(strat, ())

    assert list(declared) == ["l1"]
    assert EDMTrainingStrategy._step_computer is target_role_computer


def test_an_arm_with_no_built_losses_declares_none() -> None:
    strat = object.__new__(EDMTrainingStrategy)
    strat.loop_state = LoopState()
    strat.config = SimpleNamespace(losses=None)
    strat.env = SimpleNamespace(losses=None)

    assert target_role_computer(strat, ())[1] == {}
