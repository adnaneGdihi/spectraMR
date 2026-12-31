from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_course import (
    ScannerTwinCourseSchema,
    check_course,
    course_kind,
    course_kinds,
)


@pytest.mark.parametrize(
    "bad", [{"now_days": (0, 1)}, {"interval_days": (10, 5)}, {"treatments": ["diet"]}]
)
def test_bad_courses_raise(bad):
    with pytest.raises(ValidationError):
        ScannerTwinCourseSchema(**bad)


@pytest.mark.parametrize(
    ("patient", "kind"),
    [
        ("brain/measured", "tumour"),
        ("brain/measured/tumour", "tumour"),
        ("brain/stroke/acute", "stroke"),
        ("brain/multiple_sclerosis+stroke/chronic", "multiple_sclerosis"),
    ],
)
def test_the_course_follows_the_first_disease(patient, kind):
    assert course_kind(patient) == kind


def test_a_healthy_patient_is_refused_only_in_a_course():
    patients = ["brain/tumour", "brain/healthy"]
    check_course(SimpleNamespace(item="session", patients=patients))
    check_course(SimpleNamespace(item="course", patients=patients[:1], course=ScannerTwinCourseSchema()))
    with pytest.raises(ValueError, match="'brain/healthy' has no disease course"):
        check_course(SimpleNamespace(item="course", patients=patients))


def test_every_disease_of_a_class_develops():
    assert course_kinds("brain/stroke/acute+tumour") == ["stroke", "tumour"]
    for name in ("brain/dementia/temporal+tumour", "brain/stroke/acute+stroke/chronic"):
        with pytest.raises(ValueError, match=r"comes alone|one course twice"):
            course_kinds(name)
