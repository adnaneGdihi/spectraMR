"""``data.scanner_twin.geometry_check``: a phantom of vials scanned as the patients are, whose places say how far a
scanner distorts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_grid import pair

__all__ = ["GeometryCheckSchema", "check_geometry", "vial_places"]

_KEY = "scanner_twin.geometry_check"


class GeometryCheckSchema(BaseModel):
    """Equal vials on a square grid about the isocentre, as far as the field of view reaches."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    spacing_mm: float = Field(40.0, gt=0, description="Distance of two vials.")
    radius_mm: float = Field(10.0, gt=0)
    t1_ms: float = Field(300.0, gt=0, description="ASSUMPTION: of a doped liquid.")
    t2_ms: float = Field(100.0, gt=0, description="ASSUMPTION: of a doped liquid.")

    @model_validator(mode="after")
    def apart(self) -> GeometryCheckSchema:
        if self.spacing_mm < 3 * self.radius_mm:  # a vial is sought within two radii of its place
            raise ValueError(f"{_KEY}.spacing_mm must be 3 radius_mm or more")
        return self


def _reach(row: Any, side_mm: float) -> int:
    """How many vials fit on each side of the middle one, with what surrounds them."""
    return int((side_mm / 2 - 2 * row.radius_mm) / row.spacing_mm)


def vial_places(row: Any, fov_mm: tuple[float, float]) -> list[tuple[float, float]]:
    """``(y, x)`` of the vials that lie in the field of view with what surrounds them."""

    def axis(fov: float) -> list[float]:
        reach = _reach(row, fov)
        return [i * row.spacing_mm for i in range(-reach, reach + 1)]

    return [(y, x) for y in axis(fov_mm[0]) for x in axis(fov_mm[1])]


def check_geometry(config: Any) -> None:
    if (row := config.geometry_check) is None:
        return
    for anatomy in config.protocol_of:
        fov = pair(config.fov_mm[anatomy])
        if min(_reach(row, side) for side in fov) < 1:
            raise ValueError(
                f"{_KEY}: 3 x 3 vials do not fit the {fov} mm of {anatomy}; lower spacing_mm"
            )
        if row.radius_mm < 1.5 * max(s / n for s, n in zip(fov, pair(config.matrix), strict=True)):
            raise ValueError(f"{_KEY}.radius_mm must be 1.5 pixels of {anatomy} or more")
