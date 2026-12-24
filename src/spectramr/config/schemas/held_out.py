"""The validation twin: a digital twin applied to the loaded validation input (VALIDATION_TWIN).

``validation.gates.held_out_twin`` declares a :class:`DigitalTwinConfig` that corrupts the
input the loader delivered and the levels it is scored at. Level 1.0 is the nominal twin and
is mandatory, so every level has an anchor; a level ``s > 1`` scales every axis the twin
reads by ``s`` (``severity_scaling``). The in-distribution column is the loaded input itself.
The twin only degrades: no fiducial markers, no undersampling and no time schedule.
"""

from __future__ import annotations

import math
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .physics import DigitalTwinConfig
from .severity_axes import NATIVE_DEGRADATION_AXES

__all__ = ["NOMINAL_TWIN_LEVEL", "HeldOutTwinConfigSchema"]

#: The level that holds the twin at its declared values (the anchor every arm reports).
NOMINAL_TWIN_LEVEL = 1.0


class HeldOutTwinConfigSchema(BaseModel):
    """A degradation-only digital twin and the levels the loaded validation input is scored at."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    levels: list[float] = Field(
        min_length=1,
        description=(
            "Severity multipliers of the twin, strictly increasing and containing 1.0 (the "
            "nominal twin). Each level adds one validation forward per batch and is reported "
            "as val_<m>_valtwin_x<s>."
        ),
    )
    twin: DigitalTwinConfig = Field(
        description=(
            "The twin applied to the loaded input in degradation-only mode: enabled, "
            "marker_type none, no undersampling, no degradation ranges, schedules or severity "
            "axes, and only native progressive_degradations."
        ),
    )

    @field_validator("levels")
    @classmethod
    def _levels_are_an_anchored_ascending_grid(cls, levels: list[float]) -> list[float]:
        bad = [s for s in levels if not (math.isfinite(s) and s > 0)]
        if bad:
            raise ValueError(f"held_out_twin.levels {bad} are not finite and positive")
        if any(b <= a for a, b in pairwise(levels)):
            raise ValueError(f"held_out_twin.levels {levels} are not strictly increasing")
        if NOMINAL_TWIN_LEVEL not in levels:
            raise ValueError(
                f"held_out_twin.levels {levels} omit 1.0, the nominal twin every level is "
                "read against; add it"
            )
        if any(s < NOMINAL_TWIN_LEVEL for s in levels):
            # severity_scaling holds a level only above the nominal value.
            raise ValueError(
                f"held_out_twin.levels {levels} go below 1.0; the twin scales up from its "
                "declared values only"
            )
        return levels

    @model_validator(mode="after")
    def _twin_only_degrades(self) -> HeldOutTwinConfigSchema:
        dt = self.twin
        # A level scales the nominal strengths alone: a range remaps them, a registry
        # operator runs beside the native pipeline at a strength no level reaches.
        registry_ops = sorted(set(dt.progressive_degradations) - NATIVE_DEGRADATION_AXES)
        defects = [
            reason
            for broken, reason in (
                (not dt.enabled, "twin.enabled is false"),
                (dt.marker_type != "none", f"twin.marker_type is {dt.marker_type!r}, not none"),
                (dt.enable_undersampling, "twin.enable_undersampling is true"),
                (dt.ood_acceleration_range is not None, "twin.ood_acceleration_range is set"),
                ("degradation_ranges" in dt.model_fields_set, "twin.degradation_ranges is set"),
                (bool(dt.degradation_schedules), "twin.degradation_schedules is set"),
                (
                    bool(registry_ops),
                    f"twin.progressive_degradations names non-native operators {registry_ops}",
                ),
                (bool(dt.severity_axes), "twin.severity_axes is set"),
                (dt.apply_as_transform, "twin.apply_as_transform is true"),
                (dt.theta_prior is not None, "twin.theta_prior is set (the levels own severity)"),
            )
            if broken
        ]
        if defects:
            raise ValueError(
                "validation.gates.held_out_twin corrupts the loaded input with a "
                f"degradation-only twin, but {'; '.join(defects)}"
            )
        return self
