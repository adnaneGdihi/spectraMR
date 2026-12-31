"""The YAML of one analysis (``spectramr analyse``), read by ``infrastructure.analysis.runner``.

It has its own root: an analysis has no model, loss or training, so ``TrainingSettings`` would only
add required blocks that nothing reads. Which kinds, steps and options exist is the registries'
business; this file holds the shape alone.
"""

from pathlib import Path
from typing import Any

from pydantic import ConfigDict, Field, model_validator

from spectramr.config.schemas.strictness import StrictSchema

#: Step ids and the names a step gives its outputs: ``<id>.<output>``, and both name files.
NAME = r"^[A-Za-z0-9_-]+$"


class _Block(StrictSchema):
    model_config = ConfigDict(allow_inf_nan=False)


class AnalysisInput(_Block):
    """One file, or several of one kind (``paths``, for a port that takes many)."""

    kind: str
    path: str | None = None
    paths: tuple[str, ...] = ()
    #: ``gradients`` only: the direction file beside the b-values in ``path``.
    bvec: str | None = None
    #: ``series`` only: the repetition time, when the header holds none or a wrong one.
    tr_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_source(self) -> "AnalysisInput":
        if (self.path is None) == (not self.paths):
            raise ValueError("give path or a non-empty paths, one of the two")
        return self

    @property
    def files(self) -> tuple[str, ...]:
        return self.paths or (str(self.path),)


class AnalysisStep(_Block):
    """One registered step: ``reads`` maps its ports to inputs or to ``<step id>.<output>``."""

    name: str
    id: str | None = Field(default=None, pattern=NAME)
    reads: dict[str, str | tuple[str, ...]] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    #: False keeps the outputs in memory for later steps only.
    write: bool = True

    @property
    def key(self) -> str:
        return self.id or self.name


class AnalysisConfig(_Block):
    output: Path
    device: str | None = None
    inputs: dict[str, AnalysisInput] = Field(default_factory=dict)
    steps: tuple[AnalysisStep, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_are_unique(self) -> "AnalysisConfig":
        keys = [*self.inputs, *(step.key for step in self.steps)]
        if repeated := sorted({k for k in keys if keys.count(k) > 1}):
            raise ValueError(
                f"input names and step ids repeat: {repeated}; give repeated steps an id"
            )
        if dotted := sorted(k for k in keys if "." in k or not k):
            raise ValueError(f"names may not hold a dot: {dotted}")
        return self


class AnalysisFile(_Block):
    """The whole YAML: one ``analysis`` block."""

    analysis: AnalysisConfig


__all__ = ["NAME", "AnalysisConfig", "AnalysisFile", "AnalysisInput", "AnalysisStep"]
