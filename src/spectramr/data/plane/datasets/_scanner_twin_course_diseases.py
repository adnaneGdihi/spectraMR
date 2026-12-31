"""The states of the diseases of one ``item: course`` patient, as ``data.scanner_twin.course.diseases``
sets them. ``spectramr_io`` owns every course. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_course import course_kinds
from spectramr.config.schemas.data.scanner_twin_course_diseases import DementiaCourseSchema
from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_body import spec_of
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_ranges import span, whole
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["disease_states", "require_courses"]

_KNOB = "course.diseases"
_YEAR = 365.25


def _bleeding(row: Any, start: float, u: list[float]) -> Any:
    if row is None or u[0] >= row.share:
        return None
    library = part(_KNOB, "haemorrhage", ("Bleeding",))
    return library.Bleeding(
        day=start + span(row.day, u[1]),
        radius_mm=span(row.radius_mm, u[2]),
        count=whole(row.count, u[3]),
    )


def _stroke(row: Any, u: list[float]) -> Any:
    library = part(_KNOB, "stroke_course", ("StrokeCourse",))
    return library.StrokeCourse(
        reopened_day=None if row.reopened_day is None else span(row.reopened_day, u[0]),
        # The twin has drawn an infarct, so its own artery is the only one that holds it.
        territory="own" if row.within_territory else None,
        ventricle=span(row.ventricle, u[1]),
    )


def _white_matter(row: Any, u: list[float]) -> Any:
    if row.ml_per_year is None:
        return None
    library = part(_KNOB, "white_matter_course", ("WhiteMatterCourse",))
    return library.WhiteMatterCourse(ml_per_year=span(row.ml_per_year, u[0]))


#: Disease to the function of its block that builds the ``options`` of its course.
_OPTIONS = {"stroke": _stroke, "white_matter_disease": _white_matter}


def _settings(rows: Any, kind: str, seed: int, start: float) -> dict[str, Any]:
    """The arguments ``bleeding`` and ``options`` of the disease ``kind`` of the patient ``seed``."""
    if (row := getattr(rows, kind, None)) is None:
        return {}
    gen = generator_from_seed(derived_seed(seed, f"course.{kind}"))
    u = torch.rand(6, generator=gen).tolist()
    out = {"bleeding": _bleeding(getattr(row, "bleeding", None), start, u[:4])}
    if (build := _OPTIONS.get(kind)) is not None:
        out["options"] = build(row, u[4:])
    return {name: value for name, value in out.items() if value is not None}


def _dementia_of(row: Any, u: Sequence[float]) -> Any:
    row = row or DementiaCourseSchema()
    library = part(_KNOB, "dementia_course", ("DementiaCourse",))
    pace = row.per_year if isinstance(row.per_year, str) else span(row.per_year, u[0])
    return library.DementiaCourse(per_year=pace, start=span(row.start, u[1]))


def _dementia(config: Any, maps: Any, days: Sequence[float], seed: int) -> Sequence[Any]:
    """The patient of ``maps`` rendered again at the severity of each day."""
    library = part(_KNOB, "dementia_course", ("dementia_course",))
    gen = generator_from_seed(derived_seed(seed, "course.dementia"))
    course = _dementia_of(
        getattr(config.course.diseases, "dementia", None), torch.rand(2, generator=gen).tolist()
    )
    spec, grid = spec_of(maps, config)
    render = partial(twin_library()[2].render_patient, **grid)
    years = [day / _YEAR for day in days]
    return library.dementia_course(replace(spec, severity=None), years, render, course)


def disease_states(
    config: Any, patient_class: str, maps: Any, days: Sequence[float], *, seed: int, treatment: Any,
    growth: dict[str, Any],
) -> Sequence[Any]:  # fmt: skip
    """``maps`` on each of ``days``, every disease of ``patient_class`` developed. ``treatment`` and
    ``growth`` are those of its tumour."""
    kinds = course_kinds(patient_class)
    if kinds == ["dementia"]:
        return _dementia(config, maps, days, seed)
    library = part("item", "patient_course", ("course",))
    asked = {
        kind: _settings(config.course.diseases, kind, seed, days[0])
        | ({"treatment": treatment, **growth} if kind == "tumour" else {})
        for kind in kinds
    }
    first, *others = kinds
    if others:
        disease = part("patients", "patient_course", ("CourseDisease",)).CourseDisease
        asked[first]["also"] = tuple(disease(kind, **asked[kind]) for kind in others)
    return library.course(maps, days, kind=first, seed=seed, **{"treatment": None} | asked[first])


def require_courses(config: Any) -> None:
    """Refuse a dementia that the twin has no anatomy for at the last scan."""
    if config.item != "course" or not any(class_row(p)[1] == "dementia" for p in config.patients):
        return
    course = config.course
    last = course.now_days[1] + course.interval_days[1]
    try:
        _dementia_of(getattr(course.diseases, "dementia", None), (1.0, 1.0)).severity(last / _YEAR)
    except ValueError as exc:
        raise ValueError(f"scanner_twin.course.diseases.dementia: {exc}") from exc
