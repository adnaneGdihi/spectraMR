"""``data.scanner_twin.course.diseases``: how each simulated disease develops. ``spectramr_io`` owns the
courses; what is left unset keeps its value there, some of them ASSUMPTIONS."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

__all__ = [
    "BleedingCourseSchema",
    "CourseDiseasesSchema",
    "DementiaCourseSchema",
    "StrokeCourseSchema",
    "TumourCourseSchema",
    "WhiteMatterCourseSchema",
    "check_course_diseases",
]

_KEY = "scanner_twin.course.diseases"
_FROZEN = ConfigDict(extra="forbid", frozen=True)


def _ascending(value: tuple) -> tuple:
    if not value[0] <= value[1]:
        raise ValueError(f"{_KEY}: a range must be low <= high, got {value}")
    return value


NotNegative = Annotated[float, Field(ge=0)]
Range = Annotated[tuple[NotNegative, NotNegative], AfterValidator(_ascending)]
Positive = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(ge=0, le=1)]


class BleedingCourseSchema(BaseModel):
    """Blood that enters the lesion: one large body is a haematoma, many of about 1 mm are petechiae."""

    model_config = _FROZEN

    day: Range = Field((1.0, 1.0), description="Range of the days from the earliest scan to it.")
    radius_mm: Annotated[tuple[Positive, Positive], AfterValidator(_ascending)] = Field(
        (5.0, 5.0), description="Range of the radius of a body."
    )
    count: Annotated[
        tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]], AfterValidator(_ascending)
    ] = Field((1, 1), description="Range of the number of bodies.")
    share: float = Field(1.0, gt=0, le=1, description="Share of the patients whose lesion bleeds.")


class TumourCourseSchema(BaseModel):
    """What a tumour does besides growing; its treatments are ``course.treatments``."""

    model_config = _FROZEN

    bleeding: BleedingCourseSchema | None = Field(None, description="Blood in the tumour.")


class StrokeCourseSchema(BaseModel):
    """An infarct from the hour the artery closes, day 0."""

    model_config = _FROZEN

    bleeding: BleedingCourseSchema | None = Field(None, description="Blood in the infarct.")
    reopened_day: Range | None = Field(
        None, description="Range of the day the artery opens again; unset: it stays closed."
    )
    within_territory: bool = Field(
        False, description="Keep the growing infarct in the territory of the patient's artery."
    )
    ventricle: Annotated[tuple[Share, Share], AfterValidator(_ascending)] = Field(
        (0.0, 0.0),
        description="Range of the share of the lost tissue whose room the ventricle beside it takes.",
    )


class WhiteMatterCourseSchema(BaseModel):
    """The hyperintensities of the patient grow outwards from the ventricles."""

    model_config = _FROZEN

    ml_per_year: Range | None = Field(
        None, description="Range of the growth in the whole brain; unset: 0.56, a measured mean."
    )


class DementiaCourseSchema(BaseModel):
    """Tissue lost over years: ``now_days`` and ``interval_days`` of a year or more show it."""

    model_config = _FROZEN

    per_year: Literal["alzheimer", "ageing"] | Range = Field(
        "alzheimer", description="Share of the hippocampus lost a year, a measured one or a range."
    )
    start: Range = Field((0.1, 0.1), description="Range of the severity at the earliest scan.")


class CourseDiseasesSchema(BaseModel):
    """One block per disease of the run."""

    model_config = _FROZEN

    tumour: TumourCourseSchema | None = Field(None, description="Of a tumour.")
    stroke: StrokeCourseSchema | None = Field(None, description="Of an infarct.")
    white_matter_disease: WhiteMatterCourseSchema | None = Field(
        None, description="Of the white-matter disease of age."
    )
    dementia: DementiaCourseSchema | None = Field(None, description="Of a dementia.")


def check_course_diseases(course: Any, kinds: set[str]) -> None:
    """Refuse a block of a disease that no patient has, and a tumour that a treatment may have
    removed before it bleeds. ``kinds`` are those of the patients."""
    if (rows := course.diseases) is None:
        return
    given = {name for name in type(rows).model_fields if getattr(rows, name) is not None}
    if unread := sorted(given - kinds):
        raise ValueError(f"{_KEY} {unread}: no patient class has them; the run has {sorted(kinds)}")
    bleeding = rows.tumour.bleeding if rows.tumour else None
    treated = set(course.treatments) - {"none"}
    if bleeding is not None and treated and bleeding.day[1] > course.now_days[0]:
        raise ValueError(
            f"{_KEY}.tumour.bleeding.day reaches {bleeding.day[1]:g}, after the current scan at "
            f"{course.now_days[0]:g} at the earliest: {sorted(treated)} may leave nothing to bleed"
        )
