"""The reconstruction step's plan hook: the inputs it runs on and the terms it adds."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine.parts import with_step_batch
from spectramr.infrastructure.training.strategies.engine.terms import ValueTerm
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionStepMixin,
)


class _Replans(ReconstructionStepMixin):
    def _plan_step(self, step: TrainingStepInput) -> Any:
        return super()._plan_step(step)


def test_overriding_the_plan_is_not_the_plain_step() -> None:
    assert ReconstructionStepMixin.runs_plain_step()
    assert not _Replans.runs_plain_step()


def test_a_replaced_batch_reaches_the_field_and_the_kwargs() -> None:
    step = TrainingStepInput(batch={"a": 1}, extras={"batch": {"a": 1}, "iteration": 3})
    patched = with_step_batch(step, {"a": 2})
    assert patched.batch == patched.extras["batch"] == {"a": 2}
    assert patched.extras["iteration"] == 3
    assert step.extras["batch"] == {"a": 1}


def test_a_value_term_is_added_as_it_is() -> None:
    term = ValueTerm("loss_x", lambda ctx: torch.tensor(2.0))
    assert term.weight_key is None and term.reported
    assert term.compute(None).item() == 2.0  # type: ignore[arg-type]
    off = ValueTerm("loss_x", term.of, 0.0)
    ctx: Any = SimpleNamespace(graded=SimpleNamespace(pred=torch.ones(1)))
    assert not off.reported and off.compute(ctx).item() == 0.0
