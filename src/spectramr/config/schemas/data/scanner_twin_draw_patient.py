"""``data.scanner_twin.patients_draw``: the slice and the disease of each item's patient."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_labelled import GIVEN
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = [
    "PatientDrawSchema",
    "check_head_height",
    "check_patient_options",
    "check_patients_draw",
    "class_row",
    "class_spec",
    "drawn_fields",
    "further_diseases",
    "refuse_real_patients",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
Range = tuple[float, float]
_PREFIX = "scanner_twin"


class PatientDrawSchema(BaseModel):
    """``scanner_twin.patients_draw``: the slice and the disease of each item's patient."""

    model_config = _FROZEN

    slice_z_mm: Range | None = Field(None, description="Position of the slice from the reference.")
    severity: Range | None = Field(None, description="Of every pathology but healthy.")
    hours: Range | None = Field(None, description="Since an acute stroke.")
    territory: list[str] | None = Field(None, min_length=1, description="Of a stroke.")
    through_lesion: bool = Field(
        False,
        description="The slice of a patient with a lesion goes through its middle, and slice_z_mm counts "
        "from there; a healthy one keeps the reference slice.",
        json_schema_extra=LATE,
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> PatientDrawSchema:
        key = f"{_PREFIX}.patients_draw"
        if not any(getattr(self, n) for n in type(self).model_fields):
            raise ValueError(f"{key} draws nothing: give a range or leave the block out")
        if self.slice_z_mm and not self.slice_z_mm[0] < self.slice_z_mm[1]:
            raise ValueError(f"{key}.slice_z_mm needs low < high: {self.slice_z_mm}")
        if self.severity and not 0 < self.severity[0] < self.severity[1] <= 1:
            raise ValueError(f"{key}.severity needs 0 < low < high <= 1: {self.severity}")
        if self.hours and not 0 <= self.hours[0] < self.hours[1] <= 9:
            raise ValueError(f"{key}.hours needs 0 <= low < high <= 9: {self.hours}")
        return self


def class_row(name: str) -> tuple[str, str, str | None]:
    """``(anatomy, pathology, stage)`` of the class ``name``, of its first disease."""
    anatomy, pathology, *stage = name.split("+")[0].split("/")
    return (anatomy, pathology, stage[0] if stage else None)


def further_diseases(name: str) -> list[tuple[str, str | None]]:
    """``(pathology, stage)`` of the diseases of ``name`` after the first."""
    rows = [entry.split("/") for entry in name.split("+")[1:]]
    return [(row[0], row[1] if len(row) > 1 else None) for row in rows]


def class_spec(patients: Any, name: str, **options: Any) -> Any:
    """The ``PatientSpec`` of the library ``patients`` of one patient of the class ``name``."""
    anatomy, pathology, stage = class_row(name)
    also = tuple(patients.Disease(*disease) for disease in further_diseases(name))
    return patients.PatientSpec(anatomy, pathology, 0, stage=stage, also=also, **options)


def check_patients_draw(config: Any) -> None:
    if (draw := config.patients_draw) is None:
        return
    key = f"{_PREFIX}.patients_draw"
    for name in (*GIVEN, "physiology"):
        if getattr(config, name) is not None:
            raise ValueError(f"{key} is not simulated with {_PREFIX}.{name}")
    if config.generators or config.susceptibility:
        raise ValueError(f"{key} is not simulated with generators or susceptibility")
    parts = [p.split("+")[0].split("/") for p in config.patients]
    if draw.severity and all(p[1] == "healthy" for p in parts):
        raise ValueError(f"{key}.severity: every patient is healthy")
    if draw.through_lesion and all(p[1] == "healthy" for p in parts):
        raise ValueError(f"{key}.through_lesion: every patient is healthy")
    if draw.hours and not any(p[1:] == ["stroke", "acute"] for p in parts):
        raise ValueError(f"{key}.hours is read by brain/stroke/acute: none is listed")
    if draw.territory and not any(p[1] == "stroke" for p in parts):
        raise ValueError(f"{key}.territory is read by brain/stroke: none is listed")


def drawn_fields(config: Any) -> list[float]:
    """Every field a preset has, the ends of a drawn one included."""
    out = set()
    for preset in config.scanners.values():
        span = preset.draw.field_t if preset.draw is not None else None
        out |= {span.low, span.high} if span else {preset.field_t or config.field_t}
    return sorted(out)


def refuse_real_patients(config: Any, key: str) -> None:
    """Refuse ``key``, which acts on the body the library draws, beside measured or scanned patients."""
    for name in GIVEN:
        if getattr(config, name) is not None:
            raise ValueError(f"{key} is not offered with {_PREFIX}.{name}")


def check_head_height(config: Any) -> None:
    """``head_height_cv`` acts on simulated brains, and leaves their reference slice as it is."""
    if config.head_height_cv is None:
        return
    key = f"{_PREFIX}.head_height_cv"
    if not any(class_row(p)[0] == "brain" for p in config.patients):
        raise ValueError(f"{key} is read by brains: none is listed")
    refuse_real_patients(config, key)
    slices = config.patients_draw.slice_z_mm if config.patients_draw is not None else None
    if config.item in ("scan", "session") and slices is None:
        raise ValueError(
            f"{key} does not change the reference slice, the only one of item: {config.item}; give "
            f"{_PREFIX}.patients_draw.slice_z_mm, or use item: stack or volume"
        )


def check_patient_options(config: Any) -> None:
    """``tissue_cv`` and classes of several diseases act on simulated anatomical patients."""
    spread = config.tissue_cv
    combined = [p for p in config.patients if "+" in p]
    if spread is not None:
        values = spread if isinstance(spread, tuple) else (spread,)
        if not all(0 <= v < 0.5 for v in values):
            raise ValueError(f"{_PREFIX}.tissue_cv must be in [0, 0.5): {spread}")
    for name in GIVEN:
        if (spread is not None or combined) and getattr(config, name) is not None:
            raise ValueError(
                f"{_PREFIX}.tissue_cv and patients of several diseases are not offered with "
                f"{_PREFIX}.{name}"
            )
    for entry in combined:
        if any(more.count("/") > 1 or not more for more in entry.split("+")[1:]):
            raise ValueError(
                f"{_PREFIX}.patients: {entry!r} is not anatomy/pathology[/stage]+pathology[/stage]"
            )
    if combined and (config.generators or config.physiology is not None):
        raise ValueError(
            f"{_PREFIX}.patients {combined}: several diseases are not simulated with generators "
            "or physiology"
        )
