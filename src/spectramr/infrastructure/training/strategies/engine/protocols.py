"""The parts a strategy composes a step from. Parts keep no per-step state."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.weights import LossWeightTable

from .parts import LossInputs, Prediction, PreparedInputs, StepContext


class InputPreparer(Protocol):
    def prepare(self, step: TrainingStepInput) -> PreparedInputs: ...


class Predictor(Protocol):
    def predict(self, prepared: PreparedInputs) -> Prediction: ...


class LossInputsAdapter(Protocol):
    def adapt(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs: ...


class DeclaredLossComputer(Protocol):
    """The existing loss computers (``BaseLossComputer`` subclasses): losses and weights."""

    scheduled_weights: dict[str, float]

    @property
    def weight_table(self) -> LossWeightTable: ...

    def applied_weight(self, loss_name: str, *, epoch: int, iteration: int) -> float: ...

    def compute(
        self,
        pred: torch.Tensor,
        target: Any,
        epoch: int = ...,
        iteration: int = ...,
        losses_dict: dict[str, Any] | None = ...,
        **kwargs: Any,
    ) -> LossOutput: ...


class LossTerm(Protocol):
    """A strategy's own term; ``name`` is its column in the loss dict.

    ``weight_key`` is the loss-table name that weighs it. When it is ``None`` the term
    carries ``own_weight``: 1 for a value ``compute`` already weighted, the factor itself
    for a column logged unweighted, ``None`` for a monitoring column outside the total.
    ``reported`` is False when an already-weighted value's own weight is 0, so the term
    sinks never see it at weight 1.
    """

    @property
    def name(self) -> str: ...

    @property
    def weight_key(self) -> str | None: ...

    @property
    def own_weight(self) -> float | None: ...

    @property
    def reported(self) -> bool: ...

    def compute(self, ctx: StepContext) -> torch.Tensor: ...


class StepReporter(Protocol):
    """Monitoring columns that do not enter the total."""

    def report(self, ctx: StepContext) -> Mapping[str, torch.Tensor]: ...
