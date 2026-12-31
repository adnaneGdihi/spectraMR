"""The file of ``spectramr stress-test --scanners``: the simulated conditions every model sees.

``scanner`` and ``protocols`` blocks are overrides of ``data.scanner_twin.scanners.*`` and
``.protocols.*``; their keys are validated by that schema when a condition is built.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["StressConditionSchema", "StressSpecSchema"]

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class StressConditionSchema(BaseModel):
    """What a condition changes of the nominal one."""

    model_config = _FROZEN

    scanner: dict[str, Any] = Field(default_factory=dict, description="Scanner preset fields.")
    protocols: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Protocol fields by protocol name."
    )


class StressSpecSchema(BaseModel):
    """Simulated patients, the nominal scan and the axes along which one thing changes."""

    model_config = _FROZEN

    seed: int = Field(42, ge=0, description="Seed of the patients, noise and lines of every model.")
    patients: list[str] | None = Field(
        None, description="Patient classes; unset: those of a simulator arm (required otherwise)."
    )
    heldout_patients: int = Field(4, ge=1, description="Simulated patients per class.")
    fov_mm: dict[str, float] | None = Field(
        None, description="Field of view per anatomy; unset: the arm's or the simulator's."
    )
    measured_scan: str | None = Field(
        None,
        description="For an M4Raw arm: a scanner_twin arm whose first scanner and protocols are "
        "the measured scan settings.",
    )
    nominal: StressConditionSchema = Field(
        default_factory=StressConditionSchema,
        description="The reference condition, over the arm's own first scanner and protocols.",
    )
    axes: dict[str, dict[str, StressConditionSchema]] = Field(
        min_length=1, description="Axis name to level name to what the level changes."
    )
    grid: bool = Field(False, description="Every combination of the levels, not one at a time.")
    sense_iterations: int = Field(
        30,
        ge=0,
        description="CG iterations of the SENSE reference; 0: no SENSE row (one coil: none).",
    )
    sense_unregularised: bool = Field(
        False, description="Also report CG-SENSE without the noise-level Tikhonov weight."
    )

    @model_validator(mode="after")
    def names(self) -> StressSpecSchema:
        levels = [name for axis in self.axes.values() for name in axis]
        if empty := [a for a, rows in self.axes.items() if not rows]:
            raise ValueError(f"stress-test: axes without levels: {empty}")
        if bad := sorted({n for n in [*self.axes, *levels] if not n.replace("_", "").isalnum()}):
            raise ValueError(f"stress-test: axis and level names are letters, digits and _: {bad}")
        if "nominal" in levels:
            raise ValueError("stress-test: 'nominal' names the reference condition, not a level")
        return self
