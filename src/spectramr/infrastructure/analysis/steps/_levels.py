"""The resolution levels of a registration, shared by every step that registers."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from spectramr.infrastructure.analysis.registry import AnalysisOptions
from spectramr.infrastructure.analysis.steps._library import library

__all__ = ["LevelOptions", "Registering"]


class LevelOptions(AnalysisOptions):
    blur_mm: float = Field(ge=0)
    points: int = Field(ge=1)
    iterations: int = Field(ge=1)
    step: float = Field(gt=0)


class Registering(AnalysisOptions):
    """Options with ``levels``, coarsest first; None takes the library's for the task."""

    levels: tuple[LevelOptions, ...] | None = Field(default=None, min_length=1)

    def kw(self, *leave_out: str) -> dict[str, Any]:
        out = super().kw(*leave_out)
        if self.levels is not None:
            out["levels"] = tuple(library("spatial").Level(**v.model_dump()) for v in self.levels)
        return out
