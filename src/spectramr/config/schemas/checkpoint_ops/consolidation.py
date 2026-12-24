"""Typed config blocks of the consolidation operations (SPEC-LIFECYCLE-001 C1-C4, F5).

PROTOTYPE declarations: frozen, ``extra="forbid"``, mounted nowhere and imported by no
``__init__``. The ``checkpoint_op.py`` typed block mounts them in the implementation PR.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SelectionSchema(BaseModel):
    """Which metric scores a candidate; the mode comes from ``metrics.best_metric_mode``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    num_batches: int | None = Field(default=None, gt=0)


class BarrierSchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    grid_points: int = Field(default=5, ge=3)
    max_relative: float = Field(default=0.1, gt=0)  # [a]: unconfirmed default
    num_batches: int | None = Field(default=None, gt=0)


class EmaSelectSchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    selection: SelectionSchema


class SwaSchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    last_k: int = Field(ge=2)
    bn_recompute_batches: int = Field(default=200, gt=0)  # [a]
    barrier: BarrierSchema = Field(default_factory=BarrierSchema)
    selection: SelectionSchema


class SoupSchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    selection: SelectionSchema
    barrier: BarrierSchema = Field(default_factory=BarrierSchema)
    bn_recompute_batches: int = Field(default=200, gt=0)  # [a]
    last_k: int | None = Field(default=None, ge=2)
    extra_checkpoints: tuple[str, ...] = ()


class ModeConnectivitySchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    barrier: BarrierSchema = Field(default_factory=BarrierSchema)
    selection: SelectionSchema


class FisherSchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    num_samples: int = Field(gt=0)
    likelihood: Literal["gaussian_image"] = "gaussian_image"
