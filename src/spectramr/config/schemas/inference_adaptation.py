"""Test-time adaptation of ``spectramr infer`` and ``serve``: gradient steps on one item's own
measured k-space, on weights that are restored before the next item."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["InferenceAdaptationConfig"]


class InferenceAdaptationConfig(BaseModel):
    """``--adapt-*`` flags, or ``adapt`` of a stage of a chain. Off unless it is given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    objective: Literal["kspace_consistency", "ssdu_holdout", "replay"] = Field(
        description=(
            "Self-supervised objective. kspace_consistency: the prediction's k-space against every "
            "measured sample. ssdu_holdout: against samples withheld from the network's input "
            "(single coil, network fed the zero-filled complex image). replay: the signal formulas "
            "of a mapping network's tissue maps against the measured lines; sessions only."
        )
    )
    steps: int = Field(ge=1, description="Gradient steps per item.")
    learning_rate: float = Field(gt=0.0, allow_inf_nan=False, description="Of the Adam steps.")
    parameters: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="Adapt only the parameters whose name contains one of these; all otherwise.",
    )
