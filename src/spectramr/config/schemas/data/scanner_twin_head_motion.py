"""In-plane head motion between the volumes of a run or the offsets of a saturation scan."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["ScannerTwinHeadMotionSchema"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


class ScannerTwinHeadMotionSchema(BaseModel):
    """In-plane head motion between volumes. Each distinct pose costs one set of simulations, so
    coarser ``step_*`` are faster."""

    model_config = _FROZEN

    walk_mm: float = Field(0.05, ge=0, description="Random step per volume, mm.")
    walk_deg: float = Field(0.05, ge=0, description="Random step per volume, degrees.")
    jerk_rate: float = Field(0.02, ge=0, le=1, description="Share of volumes with a lasting jerk.")
    jerk_mm: float = Field(1.0, ge=0, description="Size of a jerk, mm.")
    jerk_deg: float = Field(1.0, ge=0, description="Size of a jerk, degrees.")
    step_mm: float = Field(0.1, ge=0, description="Poses are rounded to this; 0: not rounded.")
    step_deg: float = Field(0.1, ge=0, description="Poses are rounded to this; 0: not rounded.")

    @model_validator(mode="after")
    def something_moves(self) -> ScannerTwinHeadMotionSchema:
        walks = self.walk_mm or self.walk_deg
        if not (walks or (self.jerk_rate and (self.jerk_mm or self.jerk_deg))):
            raise ValueError("scanner_twin: this head motion moves nothing: leave it out")
        return self
