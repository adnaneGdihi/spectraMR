"""Declarations of the ``pathology_recall`` checkpoint operation (R4; declared, not computable yet).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PathologyRecallOpConfig(BaseModel):
    """The block of the operation YAML."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    classes: list[str] = Field(default_factory=lambda: ["infarct", "meningioma", "hemorrhage"])
    delta: float = Field(default=0.05, gt=0.0, lt=1.0)
    target_recall: float = Field(default=0.90, gt=0.0, le=1.0)
    weight_part: Literal["generator"] = Field(default="generator")


class PathologyRecallReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
