"""The step function hands the engine the loop's context and returns the engine's losses."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.parts import StepResult
from spectramr.infrastructure.training.strategies.engine.step import compute_step_losses
from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionStepMixin


class _Strategy:
    def __init__(self) -> None:
        self.loop_state = LoopState()
        self.loop_state.iteration = 7
        self.seen: list[Any] = []

    def _plan_step(self, step):
        self.seen.append(step)
        return step, ("term",)

    def _step_engine(self, terms):
        self.seen.append(terms)
        x = torch.ones(1, requires_grad=True)
        return SimpleNamespace(run=lambda step: StepResult({"g_total_loss": x}, x, None))


def test_the_step_carries_the_loop_context_and_records_the_graded_pair() -> None:
    strategy = _Strategy()
    x = torch.zeros(1)
    losses = compute_step_losses(strategy, input_batch=x, epoch=2, batch={"mask": x})

    step, terms = strategy.seen
    assert (step.epoch, step.iteration, terms) == (2, 7, ("term",))
    assert step.input_batch is x and step.batch == {"mask": x}
    assert losses["g_total_loss"].requires_grad and not strategy._last_prediction.requires_grad
    assert torch.equal(losses["g_total_loss"], strategy._last_prediction)
    assert strategy._last_target is None


def test_both_step_mixins_run_the_one_step() -> None:
    for mixin in (InlineObjectiveMixin, ReconstructionStepMixin):
        assert mixin.__dict__["_compute_losses_impl"] is compute_step_losses
