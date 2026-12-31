"""The step of a network that estimates parameter maps, on the step engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.weights import LossWeightTable

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepEngine, StepResult

#: One graded map and the weighted losses; ``loss_total``, their sum, is the engine's to write.
MapLosses = tuple[torch.Tensor, Mapping[str, torch.Tensor]]


@dataclass(frozen=True, slots=True)
class _GradedMaps:
    """The engine's preparer, predictor and adapter once the map losses are known."""

    output: torch.Tensor
    weighted: Mapping[str, torch.Tensor]

    def prepare(self, step: TrainingStepInput) -> PreparedInputs:
        return PreparedInputs(step.input_batch)

    def predict(self, prepared: PreparedInputs) -> Prediction:
        terms = {name: value for name, value in self.weighted.items() if name != "loss_total"}
        return Prediction(self.output, auxiliary=terms)

    def adapt(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return LossInputs(prediction.output, None)


@dataclass(frozen=True, slots=True)
class MapOrImageStep:
    """Runs the map step, or the image engine for a backbone that returns one tensor.

    Only the forward tells the two apart, so ``map_losses`` runs it and returns None for an image.
    """

    map_losses: Callable[[TrainingStepInput], MapLosses | None]
    image_engine: Callable[[], StepEngine]
    weights: LossWeightTable
    terms: tuple[LossTerm, ...]

    def run(self, step: TrainingStepInput) -> StepResult:
        found = self.map_losses(step)
        if found is None:
            return self.image_engine().run(step)
        maps = _GradedMaps(*found)
        return StepEngine(
            preparer=maps, predictor=maps, loss_inputs=maps, weights=self.weights, terms=self.terms
        ).run(step)
