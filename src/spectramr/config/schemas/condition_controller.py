"""``condition_controller``: which simulated acquisition conditions each training epoch draws."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["ConditionControllerConfigSchema", "ConditionControllerType", "ConditionStage"]


class ConditionControllerType(StrEnum):
    UNIFORM = "uniform"
    ADAPTIVE = "adaptive"


class ConditionStage(BaseModel):
    """Anatomies that become drawable from one epoch on; stages accumulate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_epoch: int = Field(ge=0)
    anatomies: list[str] = Field(min_length=1)


class ConditionControllerConfigSchema(BaseModel):
    """The two controllers differ only in ``type``; ``uniform`` reads no progress knob."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: ConditionControllerType
    floor_share: float = Field(0.3, ge=0.0, le=1.0, description="Share spread equally over cells.")
    cell_cap: float = Field(0.25, gt=0.0, le=1.0, description="Largest fresh share of one cell.")
    retention_share: float = Field(
        0.2, ge=0.0, lt=1.0, description="Share of an epoch replayed from earlier epochs."
    )
    window: int = Field(4, ge=2, description="Validation passes the progress slope is fitted on.")
    min_progress: float = Field(0.01, ge=0.0, description="A smaller absolute slope counts as 0.")
    stages: list[ConditionStage] = Field(
        default_factory=list, description="Empty: every anatomy is drawable from epoch 0."
    )
    @model_validator(mode="after")
    def validate_stages(self) -> ConditionControllerConfigSchema:
        epochs = [stage.from_epoch for stage in self.stages]
        if epochs and (epochs[0] != 0 or sorted(set(epochs)) != epochs):
            raise ValueError(
                f"condition_controller.stages.from_epoch must start at 0 and increase, got {epochs}."
            )
        return self
