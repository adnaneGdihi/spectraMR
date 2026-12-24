"""Declaration of which parameters train (SPEC-LIFECYCLE-001 F1).

Mounted as ``optimization.trainable``; read by ``apply_trainable_selection`` and stamped into
provenance under ``model.trainable_selection``.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "PrefixSelector",
    "RegexSelector",
    "RoleSelector",
    "TrainSelector",
    "TrainableSelectionSchema",
]

_FROZEN: ConfigDict = ConfigDict(extra="forbid", frozen=True)


class PrefixSelector(BaseModel):
    """A parameter is selected iff its name equals ``prefix`` or starts with ``prefix + '.'``."""

    model_config = _FROZEN
    prefix: str = Field(min_length=1)


class RegexSelector(BaseModel):
    """A parameter is selected iff ``re.fullmatch(regex, name)`` matches."""

    model_config = _FROZEN
    regex: str = Field(min_length=1)


class RoleSelector(BaseModel):
    """A parameter is selected iff its owning module class carries the registered ``role``."""

    model_config = _FROZEN
    role: str = Field(min_length=1)


#: ``extra="forbid"`` on each member makes "exactly one of prefix|regex|role" structural.
TrainSelector = PrefixSelector | RegexSelector | RoleSelector


class TrainableSelectionSchema(BaseModel):
    """Which parameters train; every other parameter is frozen and checksummed."""

    model_config = _FROZEN

    mode: Literal["all", "select"] = "all"
    train: list[TrainSelector] = Field(default_factory=list)
    expected_count: int | None = Field(default=None, ge=0)
    max_trainable_fraction: float | None = Field(default=None, gt=0, le=1)
    freeze_norm_statistics: bool = True

    @model_validator(mode="after")
    def _select_needs_a_selector(self) -> "TrainableSelectionSchema":
        if self.mode == "select" and not self.train:
            raise ValueError("trainable.mode='select' needs a non-empty `train` list")
        return self
