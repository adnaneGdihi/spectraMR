"""``data.scanner_twin.course``: when the two scans of a simulated disease course are taken."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_course_diseases import (
    CourseDiseasesSchema,
    check_course_diseases,
)
from spectramr.config.schemas.data.scanner_twin_draw_patient import further_diseases
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_treatments import (
    TREATMENTS,
    Treatment,
    TreatmentValuesSchema,
    check_treatments,
)

__all__ = ["ScannerTwinCourseSchema", "check_course", "course_kind", "course_kinds"]

#: Pathology of a patient class to the disease its course follows. A measured brain without a tumour
#: starts one; a healthy analytic patient has no disease.
_COURSE_KINDS = {
    "tumour": "tumour",
    "measured": "tumour",
    "stroke": "stroke",
    "multiple_sclerosis": "multiple_sclerosis",
    "haemorrhage": "haemorrhage",
    "white_matter_disease": "white_matter_disease",
    "dementia": "dementia",
}


def course_kind(patient_class: str) -> str:
    """The disease the course of ``patient_class`` follows; a class without one raises."""
    _, pathology, *stage = patient_class.split("+")[0].split("/")
    pathology = "tumour" if stage == ["tumour"] else pathology
    if pathology not in _COURSE_KINDS:
        raise ValueError(
            f"scanner_twin.patients: {patient_class!r} has no disease course; "
            f"known {sorted(_COURSE_KINDS)}"
        )
    return _COURSE_KINDS[pathology]


def course_kinds(patient_class: str) -> list[str]:
    """Every disease that develops in ``patient_class``, the first one first."""
    anatomy = patient_class.split("/")[0]
    more = [course_kind(f"{anatomy}/{name}") for name, _ in further_diseases(patient_class)]
    out = [course_kind(patient_class), *more]
    if more and "dementia" in out:
        raise ValueError(
            f"scanner_twin.patients: {patient_class!r}: in a course a dementia comes alone, since the "
            "library renders its years and has no course of it beside another disease"
        )
    if len(set(out)) < len(out):
        raise ValueError(f"scanner_twin.patients: {patient_class!r} has one course twice")
    return out


def check_course(config: Any) -> None:
    """Refuse a patient class without a disease course in ``item: course``, and settings of a disease
    that no class has."""
    if config.item == "course":
        kinds = {kind for patient in config.patients for kind in course_kinds(patient)}
        check_course_diseases(config.course, kinds)


class ScannerTwinCourseSchema(BaseModel):
    """Day 0 is the start of the course; the current scan and the later one are drawn per item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    now_days: tuple[float, float] = Field(
        (30.0, 120.0), description="Range of the day of the current scan."
    )
    interval_days: tuple[float, float] = Field(
        (30.0, 180.0), description="Range of the days from the current scan to the later one."
    )
    seed_start_day: float = Field(
        300.0,
        ge=0,
        description="Day of the earliest scan of a tumour grown from a seed (a patient without a "
        "lesion): it stays small until about then.",
    )
    treatments: list[Treatment] = Field(
        default_factory=lambda: list(TREATMENTS[:4]),
        min_length=1,
        description="Drawn uniformly for a tumour. chemoradiotherapy: both from the same day; the network "
        "then needs num_treatments: 5.",
    )
    treatment_start_days: float = Field(
        1.0, ge=0, description="Days from the current scan to the first of the treatment.",
        json_schema_extra=LATE,
    )  # fmt: skip
    treatment_values: TreatmentValuesSchema | None = Field(
        None, description="Schedules and doses in place of the library's.", json_schema_extra=LATE
    )
    diseases: CourseDiseasesSchema | None = Field(
        None,
        description="How each disease develops: bleeding, an artery that opens again, rates.",
        json_schema_extra=LATE,
    )

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinCourseSchema:
        for name in ("now_days", "interval_days"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"scanner_twin.course.{name} must be 0 < low <= high")
        check_treatments(self)
        return self
