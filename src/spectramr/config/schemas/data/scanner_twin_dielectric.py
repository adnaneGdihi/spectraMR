"""``data.scanner_twin.scanners.*.coils.dielectric``: the head and the array of the wavelength model."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.core.native_extension import extension_submodule

__all__ = ["DielectricSchema", "dielectric_fields", "dielectric_options"]

_USER = "data.scanner_twin.scanners.*.coils"


class DielectricSchema(BaseModel):
    """One medium inside the array. Unset: the library's value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    body: Literal["cylinder", "sphere"] = Field(
        "cylinder",
        description="cylinder: about z, inside a ring of wire pairs, above 1.5 T. sphere: about the isocentre, "
        "inside a ring of loops that face it, as a spherical phantom, at any field; the "
        "exact solution, with its transmit field.",
        json_schema_extra=LATE,
    )
    loop_radius_mm: float | None = Field(
        None, gt=0, description="Radius of each loop of body: sphere.", json_schema_extra=LATE
    )
    head_radius_mm: float | None = Field(
        None, gt=0, description="Radius of the cylinder or the sphere; unset, for a cylinder: 100."
    )
    array_radius_mm: float | None = Field(
        None, gt=0, description="Radius of the array; unset: 1.3 of the cylinder's, at least 1.1."
    )
    eps_r: float | None = Field(
        None, ge=1, description="Relative permittivity; unset: that of brain at the field; of a sphere: "
        "that of water."
    )
    sigma_s_m: float | None = Field(
        None, ge=0, description="Conductivity, S/m; unset: that of brain at the field; "
        "of a sphere: 0."
    )

    @model_validator(mode="after")
    def fits_body(self) -> DielectricSchema:
        key = "scanner_twin.scanners.*.coils.dielectric"
        if self.body == "cylinder":
            if self.loop_radius_mm is not None:
                raise ValueError(f"{key}.loop_radius_mm is read with body: sphere")
        elif None in (self.head_radius_mm, self.array_radius_mm, self.loop_radius_mm):
            raise ValueError(
                f"{key}: body sphere needs head_radius_mm, array_radius_mm and loop_radius_mm"
            )
        return self


def dielectric_options(coils: Any) -> dict[str, float]:
    """The keywords of ``spectramr_io.scanner_fields.dielectric_maps`` that ``coils`` sets; of a sphere,
    those of ``sphere_fields.sphere_maps``."""
    row = coils.dielectric
    if row is None:
        return {}
    given = {
        "radius_mm": row.head_radius_mm,
        "coil_radius_mm": row.array_radius_mm if row.body == "cylinder" else None,
        "eps_r": row.eps_r,
        "sigma_s_m": row.sigma_s_m,
    }
    return {name: value for name, value in given.items() if value is not None}


def _sphere(coils: Any, where: Any, n_coils: int, field_t: float) -> tuple[Any, Any]:
    user, row = f"{_USER}.dielectric.body: sphere", coils.dielectric
    ring = extension_submodule(user, "scanner_fields", ("loop_ring",)).loop_ring(
        n_coils, array_radius_mm=row.array_radius_mm, loop_radius_mm=row.loop_radius_mm
    )
    library = extension_submodule(user, "sphere_fields", ("sphere_maps",))
    return library.sphere_maps(where, ring, field_t=field_t, **dielectric_options(coils))


def dielectric_fields(
    coils: Any, where: Any, n_coils: int, field_t: float, *, seed: int
) -> tuple[Any, Any]:
    """The receive maps and the transmit scale at ``where`` of ``n_coils`` around the body of ``coils``.
    ``seed`` turns the array about a cylinder."""
    if coils.dielectric is not None and coils.dielectric.body == "sphere":
        return _sphere(coils, where, n_coils, field_t)
    library = extension_submodule(f"{_USER}.kind", "scanner_fields", ("dielectric_maps",))
    return library.dielectric_maps(
        where, n_coils, field_t=field_t, seed=seed, **dielectric_options(coils)
    )
