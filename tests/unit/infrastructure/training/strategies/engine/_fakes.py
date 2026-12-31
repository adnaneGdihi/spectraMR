"""Fake parts that append to a shared call log."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    Prediction,
    PreparedInputs,
    StepEngine,
)
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.weights import LossWeightSpec, LossWeightTable


def table(warmup: int = 0, **weights: float) -> LossWeightTable:
    specs = {
        name: LossWeightSpec(name, w, True, "test", warmup_gated=warmup > 0)
        for name, w in weights.items()
    }
    return LossWeightTable(specs, warmup_iterations=warmup, warmup_losses=frozenset(weights))


class Preparer:
    def __init__(self, log):
        self.log = log

    def prepare(self, step):
        self.log.append("prepare")
        return PreparedInputs(model_input=step.input_batch)


class Predictor:
    def __init__(self, log, auxiliary=None):
        self.log, self.auxiliary = log, auxiliary or {}

    def predict(self, prepared):
        self.log.append("predict")
        return Prediction(output=prepared.model_input * 2, auxiliary=self.auxiliary)


class Adapter:
    def __init__(self, log):
        self.log = log

    def adapt(self, step, prepared, prediction):
        self.log.append("adapt")
        return LossInputs(
            pred=prediction.output,
            target=step.target_batch,
            metrics_pred=prediction.output,
            kwargs={"mask": "m"},
        )


class Computer:
    def __init__(self, log, weights=None):
        self.log, self.seen = log, None
        self.weight_table = weights or table()
        self.scheduled_weights = {}

    def applied_weight(self, loss_name, *, epoch, iteration):
        if loss_name in self.scheduled_weights:
            return self.scheduled_weights[loss_name]
        return self.weight_table.weight(loss_name, iteration=iteration)

    def compute(self, pred, target, epoch=0, iteration=0, losses_dict=None, **kwargs):
        self.log.append("declared")
        self.seen = (epoch, iteration, losses_dict, kwargs)
        value = (pred - target).abs().mean()
        return LossOutput(total=value, components={"l1": value})


class Term:
    def __init__(self, log, name, weight_key, value=1.0, reported=True, own_weight=1.0):
        self.log, self.name, self.weight_key, self.value = log, name, weight_key, value
        self.reported, self.own_weight = reported, own_weight

    def compute(self, ctx):
        self.log.append(self.name)
        return ctx.graded.pred.abs().mean() * 0 + self.value


class Reporter:
    def __init__(self, log):
        self.log = log

    def report(self, ctx):
        self.log.append("report")
        return {"psnr": ctx.graded.metrics_pred.new_tensor(7.0)}


def engine(log, **overrides):
    parts = {
        "preparer": Preparer(log),
        "predictor": Predictor(log),
        "loss_inputs": Adapter(log),
        "computer": Computer(log),
    }
    parts.update(overrides)
    if parts["computer"] is None:
        parts.setdefault("weights", table())
    return StepEngine(**parts)


def step(iteration: int = 0) -> TrainingStepInput:
    return TrainingStepInput(
        input_batch=torch.ones(1, 1, 2, 2, requires_grad=True),
        target_batch=torch.zeros(1, 1, 2, 2),
        epoch=3,
        iteration=iteration,
    )
