"""Stand in for the shared reconstruction step while keeping the strategy's plan."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import StepEngine
from tests.utils.weight_table_stub import weight_table


def shared_step_stub(fake: Callable[..., dict]) -> Callable[..., dict]:
    """A ``_compute_losses_impl`` that runs ``_plan_step``, then ``fake``, then the terms.

    ``fake`` replaces the model forward and the declared losses. As in the engine, a
    term's column is detached and its gradient travels in the total.
    """

    def step_impl(
        self: Any, input_batch: Any = None, target_batch: Any = None, epoch: int = 0, **kwargs: Any
    ) -> dict:
        step = TrainingStepInput(
            input_batch=input_batch,
            target_batch=target_batch,
            epoch=epoch,
            iteration=int(kwargs.get("iteration", 0) or 0),
            batch=kwargs.get("batch"),
            extras=kwargs,
        )
        step, terms = self._plan_step(step)
        losses = fake(
            self,
            input_batch=step.input_batch,
            target_batch=step.target_batch,
            epoch=epoch,
            **step.extras,
        )
        pred = getattr(self, "_last_prediction", None)
        graded = SimpleNamespace(
            pred=step.input_batch if pred is None else pred,
            target=getattr(self, "_last_target", None),
        )
        ctx = SimpleNamespace(step=step, graded=graded, target=graded.target)
        bound = vars(self).keys() & {"_loss_weight_table", "config"}
        weights = self._weight_table if bound else weight_table({})
        engine = StepEngine(
            preparer=None, predictor=None, loss_inputs=None, weights=weights, terms=terms
        )
        key = "loss_total" if "loss_total" in losses else "g_total_loss"
        total, _ = engine._add_terms(ctx, losses.get(key, torch.zeros(())), losses, None)
        if key in losses:
            losses[key] = total
        return losses

    return step_impl
