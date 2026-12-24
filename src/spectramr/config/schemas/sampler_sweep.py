"""``validation.sampling.sweep``: score the held-out test set once per sampler setting.

The grid rules live in :func:`sweep_grid_refusal`, the one owner: the schema validator
raises on its answer at load, and the run's admission
(``infrastructure/training/sampler_sweep_admission.py``) reads it as its first rows.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: The closed set of sweepable sampler arguments.
SWEEP_AXES: tuple[str, ...] = ("nfe", "cfg")

#: One reason per refused grid shape.
GRID_REASONS: dict[str, str] = {
    "unknown_axis": f"validation.sampling.sweep.axis must be one of {SWEEP_AXES}",
    "empty_grid": "validation.sampling.sweep.values is empty",
    "non_finite": "validation.sampling.sweep.values holds a non-finite value",
    "below_one": "validation.sampling.sweep.values must all be >= 1",
    "duplicate": "validation.sampling.sweep.values repeats a value",
    "not_increasing": "validation.sampling.sweep.values must be strictly increasing",
    "nfe_not_integer": "validation.sampling.sweep.values must be integers under axis=nfe",
}


def sweep_grid_refusal(axis: str, values: tuple[float, ...]) -> str | None:
    """The first refused grid shape, as a ``GRID_REASONS`` key, else ``None``.

    Order: axis, empty, non-finite, below one, duplicate, not increasing, nfe integrality.
    """
    if axis not in SWEEP_AXES:
        return "unknown_axis"
    if not values:
        return "empty_grid"
    if not all(math.isfinite(v) for v in values):
        return "non_finite"
    if any(v < 1 for v in values):
        return "below_one"
    if len(set(values)) != len(values):
        return "duplicate"
    if any(b <= a for a, b in pairwise(values)):
        return "not_increasing"
    if axis == "nfe" and any(float(v) != int(v) for v in values):
        return "nfe_not_integer"
    return None


class SamplerSweepConfigSchema(BaseModel):
    """One sampler argument swept over a grid on the held-out test pass."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    axis: Literal["nfe", "cfg"] = Field(
        description=(
            "The sampler argument the grid sets. `nfe`: the reverse step count handed to the "
            "validation sampler (the value `validation.sampling.steps` would set; a CFG "
            "sampler evaluates the network twice per step). `cfg`: the classifier-free "
            "guidance scale, admitted only for the field_guided_diffusion strategy."
        ),
    )
    values: tuple[float, ...] = Field(
        description=(
            "Grid values, >= 1, unique and strictly increasing; integers under `nfe`, and no "
            "larger than the diffusion horizon (one below it for the pixel-epsilon sampler, whose "
            "full-horizon chain is ancestral). Each value is one extra test pass on the "
            "same weights, so the cost is the sum of the grid's step counts per slice."
        ),
    )

    @model_validator(mode="after")
    def _grid_is_valid(self) -> SamplerSweepConfigSchema:
        key = sweep_grid_refusal(self.axis, self.values)
        if key is not None:
            raise ValueError(f"{GRID_REASONS[key]} (got {list(self.values)}).")
        return self


__all__ = ["GRID_REASONS", "SWEEP_AXES", "SamplerSweepConfigSchema", "sweep_grid_refusal"]
