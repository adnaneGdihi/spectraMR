"""``data.scanner_twin.magnetic_tissue``: blood outside its vessels, the iron of the deep nuclei, and the field
that these and calcium make around themselves. ``spectramr_io`` owns the values. SIMULATED."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, refuse_real_patients
from spectramr.config.schemas.data.scanner_twin_generators import chosen
from spectramr.config.schemas.data.scanner_twin_inserted import HOSTS, check_placed

__all__ = [
    "BleedSchema",
    "HaematomaSchema",
    "MagneticTissueSchema",
    "MicrobleedsSchema",
    "bleed_row",
    "check_magnetic_tissue",
    "magnetic_field",
]

_KEY = "scanner_twin.magnetic_tissue"
Range = tuple[float, float]
Nucleus = Literal["globus_pallidus", "putamen", "caudate", "thalamus"]


_FROZEN = ConfigDict(extra="forbid", frozen=True)


def _ordered(name: str, value: tuple, least: float, *, equal: bool) -> None:
    if not (value[0] >= least if equal else value[0] > least) or not value[0] <= value[1]:
        raise ValueError(
            f"{_KEY}: {name} must be {least:g} {'<=' if equal else '<'} low <= high: {value}"
        )


class HaematomaSchema(BaseModel):
    """One body of blood; its age gives its tissue: a rim of haemosiderin around fluid after 14 days."""

    model_config = _FROZEN

    age_days: Range = Field(description="Range of the days since the blood left its vessel.")
    radius_mm: Range = Field((5.0, 15.0), description="Range of the radius.")
    mass_effect: bool = Field(
        False, description="Whether it pushes the tissue around it aside by its volume of that day."
    )

    @model_validator(mode="after")
    def ordered(self) -> HaematomaSchema:
        _ordered("age_days", self.age_days, 0, equal=True)
        _ordered("radius_mm", self.radius_mm, 0, equal=False)
        return self


class MicrobleedsSchema(BaseModel):
    """Small deposits of haemosiderin."""

    model_config = _FROZEN

    count: tuple[int, int] = Field(description="Range of their number.")
    radius_mm: Range = Field((1.0, 2.5), description="Range of the radius, drawn for each.")
    tissues: list[str] | None = Field(
        None, min_length=1, description="Tissues they are drawn in; unset: all of the brain."
    )

    @model_validator(mode="after")
    def ordered(self) -> MicrobleedsSchema:
        _ordered("count", self.count, 1, equal=True)
        _ordered("radius_mm", self.radius_mm, 0, equal=False)
        return self


class BleedSchema(BaseModel):
    """What bleeds in the patients of a class."""

    model_config = _FROZEN

    haematoma: HaematomaSchema | None = None
    microbleeds: MicrobleedsSchema | None = None
    share: float = Field(1.0, gt=0, le=1, description="Share of the patients that bleed.")

    @model_validator(mode="after")
    def bleeds(self) -> BleedSchema:
        if self.haematoma is None and self.microbleeds is None:
            raise ValueError(f"{_KEY}.bleeds: give haematoma, microbleeds or both")
        return self


class MagneticTissueSchema(BaseModel):
    """Tissue that a magnetic field finds. Its T2* follows ``scanner_twin.r2_prime``."""

    model_config = _FROZEN

    bleeds: dict[str, BleedSchema] = Field(
        default_factory=dict,
        description="Per patient class or its prefix, blood put into the brain, such as brain/healthy.",
    )
    iron: dict[Nucleus, Range] | None = Field(
        None,
        description="Names the deep nuclei of a simulated brain and gives each this range of times its mean iron; "
        "1 for one that is not listed, so {} is the mean in all four.",
    )
    field: bool = Field(
        True,
        description="Whether blood, calcium and iron, of a disease too, make an off-resonance around them.",
    )

    @model_validator(mode="after")
    def loads(self) -> MagneticTissueSchema:
        for name, span in (self.iron or {}).items():
            _ordered(f"iron.{name}", span, 0, equal=True)
        if not self.field and not self.bleeds and self.iron is None:
            raise ValueError(f"{_KEY} with field: false needs bleeds or iron")
        return self


def magnetic_field(config: Any) -> bool:
    """Whether the magnetic tissue of a patient shifts the frequency around it."""
    return config.magnetic_tissue is not None and config.magnetic_tissue.field


def bleed_row(config: Any, patient_class: str) -> BleedSchema | None:
    """What bleeds in ``patient_class``: the entry of the longest key that is it or a prefix."""
    if (row := config.magnetic_tissue) is None:
        return None
    found = chosen(row.bleeds, patient_class)
    return found and found[1]


def check_magnetic_tissue(config: Any) -> None:
    """Refuse what no patient of the run has, and iron that nothing sees."""
    if (row := config.magnetic_tissue) is None:
        return
    if not any(class_row(p)[0] == "brain" for p in config.patients):
        raise ValueError(f"{_KEY} is read by brains: none is listed")
    for key, bleed in row.bleeds.items():
        where = f"{_KEY}.bleeds.{key}"
        if bleed.haematoma is not None:
            host = HOSTS["haemorrhage_acute"]
            check_placed(config, where, key, "haematoma", host, host.tissues)
        if (small := bleed.microbleeds) is not None:
            host = HOSTS["microbleed"]
            sites = tuple(small.tissues or host.tissues)
            check_placed(config, where, key, "microbleeds", host, sites)
    if row.iron is not None:
        refuse_real_patients(config, f"{_KEY}.iron")
        if not row.field and config.r2_prime == "off":
            raise ValueError(f"{_KEY}.iron changes T2* and the field: r2_prime and field are off")
