"""``data.scanner_twin.rodent``: how the mice and rats of a run differ. ``spectramr_io.rodent`` owns the
animals: what it refuses is raised when the config is loaded. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, drawn_fields
from spectramr.config.schemas.data.scanner_twin_grid import slice_of
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_OPTIONS
from spectramr.config.schemas.data.scanner_twin_patient_kinds import PATIENT_ROWS
from spectramr.core.native_extension import extension_submodule
from spectramr.core.ranges import bounds

__all__ = ["RODENTS", "RodentSchema", "check_rodents"]

#: Anatomy to the species and the region of the library's ``RodentSpec``.
RODENTS: dict[str, tuple[str, str]] = {
    f"{species}_{region}": (species, region)
    for species in ("mouse", "rat")
    for region in ("brain", "trunk")
}
#: The rows of ``ITEM_OPTIONS`` that act on the tissues or the body of a human patient.
_OF_HUMANS = (
    *PATIENT_ROWS, "heart_function", "susceptibility", "patient_field", "susceptibility_dephasing",
    "r2_prime_named", "ivim", "diffusion_tensor", "asl", "contrast_minutes", "spin_physics",
    "grown_generator", "learned_generator",
)  # fmt: skip
#: The library draws no animal further than this from the mean size, in standard deviations.
_MOST = 2


class RodentSchema(BaseModel):
    """The animals of the classes ``mouse_brain``, ``mouse_trunk``, ``rat_brain`` and ``rat_trunk``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    size_cv: float = Field(
        ..., gt=0, le=0.2, description="Spread of the length of an animal; no two are alike by it."
    )
    z_mm: float | tuple[float, float] = Field(
        0.0, description="Place of the slice, to the tail; a range is drawn from once per animal."
    )

    @model_validator(mode="after")
    def ordered(self) -> RodentSchema:
        low, high = bounds(self.z_mm)
        if isinstance(self.z_mm, tuple) and not low < high:
            raise ValueError(f"scanner_twin.rodent.z_mm needs low < high: {self.z_mm}")
        return self


def _reach_mm(config: Any, anatomy: str) -> float:
    """How far from its middle slice an item images."""
    if config.volume is not None:
        return config.volume.partitions // 2 * config.volume.slice_mm
    return (config.neighbor_slices or 0) * slice_of(config, anatomy)


def check_rodents(config: Any) -> None:
    """Refuse a block without its classes or the other way round, a disease, an option about a human, and
    a field or a slice that the library draws no animal at."""
    key, row = "scanner_twin.rodent", config.rodent
    classes = {p: class_row(p) for p in config.patients if class_row(p)[0] in RODENTS}
    if bool(classes) != (row is not None):
        raise ValueError(f"{key} is read by patients of {list(RODENTS)}: declare both or neither")
    if row is None:
        return
    if ill := [p for p in classes if not p.endswith("/healthy")]:
        raise ValueError(f"{key}: {ill}: a rodent has no disease, only anatomy/healthy")
    for name in _OF_HUMANS:
        option = ITEM_OPTIONS[name]
        if option.used and (paths := option.used(config)):
            raise ValueError(f"{key} is not offered with {', '.join(paths)}, of a human patient")
    library = extension_submodule(f"data.{key}", "rodent", ("RodentSpec", "render_rodent"))
    smallest = 1 - _MOST * row.size_cv
    for anatomy, _, _ in classes.values():
        reach, spec = _reach_mm(config, anatomy), library.RodentSpec(*RODENTS[anatomy])
        low, high = bounds(row.z_mm)
        for field_t in drawn_fields(config):
            for z in {low - reach, high + reach}:
                try:  # that slice of the smallest animal is this one of the mean
                    library.render_rodent(
                        spec, matrix=16, fov_mm=config.fov_mm[anatomy], field_t=field_t,
                        z_mm=z / smallest,
                    )  # fmt: skip
                except ValueError as exc:
                    raise ValueError(
                        f"{key}: {anatomy} at {field_t:g} T, {z:g} mm from its middle, in the "
                        f"smallest animal of size_cv {row.size_cv:g}: {exc}"
                    ) from exc
