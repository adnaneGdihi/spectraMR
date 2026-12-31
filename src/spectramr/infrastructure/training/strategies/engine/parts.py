"""Frozen values the step engine hands from one part to the next."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput


def with_step_batch(step: TrainingStepInput, batch: Any) -> TrainingStepInput:
    """``step`` with another batch, on the field and in the kwargs the context reads."""
    return replace(step, batch=batch, extras={**step.extras, "batch": batch})


@dataclass(frozen=True, slots=True)
class PreparedInputs:
    """What the generator is called with, and the batch context the later parts read."""

    model_input: torch.Tensor
    forward_kwargs: Mapping[str, Any] = field(default_factory=dict)
    batch_context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Prediction:
    """One generator forward, with what a later forward would overwrite."""

    output: torch.Tensor
    #: What the strategy's own terms read beside the output, in the shape they agree on.
    intermediates: Any = None
    #: Already-weighted terms of this forward, added to the total in order.
    auxiliary: Mapping[str, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LossInputs:
    """The pair the losses grade, the kwargs they read and the prediction the metrics score.

    ``target`` is ``None`` for a self-supervised step, whose terms read the rest of the context.
    """

    pred: torch.Tensor
    target: torch.Tensor | None
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    metrics_pred: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class StepContext:
    """What a loss term or a reporter may read about the step."""

    step: TrainingStepInput
    prepared: PreparedInputs
    prediction: Prediction
    graded: LossInputs

    @property
    def target(self) -> torch.Tensor:
        """The graded target; raises on a step that has none."""
        if self.graded.target is None:
            raise ValueError("a loss term grades a (prediction, target) pair: no target here")
        return self.graded.target


@dataclass(frozen=True, slots=True)
class StepResult:
    """The step's loss dict and the grad-carrying pair it graded."""

    losses: dict[str, torch.Tensor]
    pred: torch.Tensor
    target: torch.Tensor | None
