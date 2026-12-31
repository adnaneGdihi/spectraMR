"""Diseases of the arteries of a net, and blood that does not follow the wall: blocks of
``vessel_physics``. SIMULATED; the sizes of an aneurysm are published, the added flows are ASSUMPTIONS.

``scanner_twin_vessel_disease_check`` refuses what a net has no place for.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "ScannerTwinAneurysmSchema",
    "ScannerTwinPlaqueSchema",
    "ScannerTwinSeparationSchema",
    "ScannerTwinSwirlSchema",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
Range = tuple[float, float]


class ScannerTwinAneurysmSchema(BaseModel):
    """A sac, open to an artery through a neck. Without ``vortex`` and ``neck_jet`` its blood is slow, for
    the flow of a net has no inertia."""

    model_config = _FROZEN

    part: str = Field(description="The part of the net that it sits on.")
    share: float = Field(1.0, gt=0, le=1, description="Share of the patients that have it.")
    dome_mm: Range | None = Field(
        None, description="Range of its diameter; unset: the published distribution."
    )
    neck_mm: Range | None = Field(
        None,
        description="Range of the width of its opening; unset: the published distribution, of a brain.",
    )
    at_mm: float | None = Field(
        None, ge=0, description="Its place along the part; unset: a known place of a brain."
    )
    direction: tuple[float, float, float] | None = Field(
        None, description="Where it points (x, y, z); given together with at_mm."
    )
    vortex: float | None = Field(
        None, ge=-1, le=1, description="Speed of the turn in the sac over that in the artery."
    )
    neck_jet: float | None = Field(
        None, gt=0, le=1, description="Speed of the blood through the neck over that in the artery."
    )

    @field_validator("dome_mm", "neck_mm")
    @classmethod
    def ordered(cls, value: Range | None) -> Range | None:
        if value is not None and not 0 < value[0] <= value[1]:
            raise ValueError(f"vessel_physics.aneurysm needs 0 < low <= high, got {value}")
        return value

    @model_validator(mode="after")
    def complete(self) -> ScannerTwinAneurysmSchema:
        if (self.at_mm is None) != (self.direction is None):
            raise ValueError("vessel_physics.aneurysm: give at_mm and direction together")
        if self.neck_mm and not self.dome_mm:
            raise ValueError(
                "vessel_physics.aneurysm.neck_mm needs dome_mm: a published dome may be smaller"
            )
        if self.neck_mm and self.dome_mm and self.neck_mm[1] >= self.dome_mm[0]:
            raise ValueError("vessel_physics.aneurysm: every neck_mm must be below every dome_mm")
        if self.vortex == 0:
            raise ValueError("vessel_physics.aneurysm.vortex: 0 adds nothing: leave it out")
        return self


class ScannerTwinPlaqueSchema(BaseModel):
    """What narrows the artery at ``jet``: fibrous tissue, a lipid core under a cap, and calcium."""

    model_config = _FROZEN

    outward: float = Field(
        0.15, ge=0, le=0.5, description="Growth of the outer wall over the radius of the artery."
    )
    cap_mm: float = Field(0.6, ge=0, description="Thickness of the cap over the lipid.")
    lipid: float = Field(0.4, ge=0, le=1, description="Share of the way round that is lipid.")
    calcium: float = Field(0.2, ge=0, le=1, description="Share of the way round that is calcium.")

    @model_validator(mode="after")
    def fits_round(self) -> ScannerTwinPlaqueSchema:
        if self.lipid + self.calcium > 1:
            raise ValueError("vessel_physics.plaque: lipid + calcium is at most 1")
        return self


class ScannerTwinSeparationSchema(BaseModel):
    """Blood that is slow, or turns round, at the outer wall of a branch."""

    model_config = _FROZEN

    part: str = Field(description="The branch.")
    parent: str = Field(description="The part that it leaves.")
    strength: float = Field(1.3, gt=0, le=2, description="Above 1 blood turns round at the wall.")
    length_radii: float = Field(6.0, ge=2, le=20, description="Its length over the radius.")


class ScannerTwinSwirlSchema(BaseModel):
    """Blood that turns about the axis of a vessel without branches."""

    model_config = _FROZEN

    vessel: str = Field(description="A vessel of the slab that is not a net.")
    share: float = Field(
        ge=-1,
        le=1,
        description="Speed round the axis over that along it; positive: a right-handed screw.",
    )

    @field_validator("share")
    @classmethod
    def turns(cls, value: float) -> float:
        if value == 0:
            raise ValueError("vessel_physics.swirl.share: 0 adds nothing: leave it out")
        return value
