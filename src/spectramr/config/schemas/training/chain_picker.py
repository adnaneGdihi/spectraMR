"""Who picks the chain of each synthesised volume, and the contrast step before it."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from spectramr.config.schemas.severity_axes import SeverityAxis
from spectramr.config.schemas.strictness import StrictSchema

__all__ = ["LEARNED_PICKERS", "ChainPickerConfig", "ContrastStepConfig"]

LEARNED_PICKERS = ("regression", "policy")


class ChainPickerConfig(StrictSchema):
    """``training.quality_matching.picker``."""

    name: Literal["fixed", "search", "regression", "policy"] = Field(
        default="fixed",
        description=(
            "'fixed': the one fitted chain for every volume. 'search': the chain fitter runs "
            "per volume. 'regression', 'policy': a trained degradation_policy network picks."
        ),
    )
    checkpoint: str | None = Field(
        default=None, description="Weights of the network; a file or a run directory."
    )
    sha256: str | None = Field(default=None, description="The file's hash, when pinned.")
    hidden: int = Field(default=64, ge=1, description="Width the network was trained with.")
    severity_axes: dict[str, SeverityAxis] = Field(
        default_factory=dict,
        description="training.degradation_policy.severity_axes of the run that trained the network.",
    )
    training_people: Literal["record", "unknown"] = Field(
        default="record",
        description="'record': the sidecar naming the training people must exist; 'unknown' is stamped.",
    )

    @model_validator(mode="after")
    def _checkpoint_belongs_to_a_network(self) -> ChainPickerConfig:
        learned = self.name in LEARNED_PICKERS
        if learned and self.checkpoint is None:
            raise ValueError(f"picker.name: {self.name} needs picker.checkpoint")
        if not learned and (self.checkpoint or self.sha256):
            raise ValueError(f"picker.name: {self.name} reads no checkpoint")
        if not learned and self.severity_axes:
            raise ValueError(f"picker.name: {self.name} reads no severity_axes")
        return self


class ContrastStepConfig(StrictSchema):
    """``training.quality_matching.contrast_step``: the low-field converter before the picker."""

    people: str = Field(
        description=(
            "JSON list of {name, t1w, t2w, labels, split}: prepared 3 T volumes and label map "
            "per person. They replace the high-quality volumes."
        )
    )
    protocol: str = Field(description="Low-field protocol of the converter; it sets the grid.")
    contrast: Literal["T1w", "T2w"]
