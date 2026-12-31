"""The composed step engine: inputs, prediction, declared losses, strategy terms, total."""

from .engine import TOTAL_LOSS_KEY, StepEngine
from .parts import LossInputs, Prediction, PreparedInputs, StepContext, StepResult
from .protocols import (
    DeclaredLossComputer,
    InputPreparer,
    LossInputsAdapter,
    LossTerm,
    Predictor,
    StepReporter,
)

__all__ = [
    "TOTAL_LOSS_KEY",
    "DeclaredLossComputer",
    "InputPreparer",
    "LossInputs",
    "LossInputsAdapter",
    "LossTerm",
    "Prediction",
    "Predictor",
    "PreparedInputs",
    "StepContext",
    "StepEngine",
    "StepReporter",
    "StepResult",
]
