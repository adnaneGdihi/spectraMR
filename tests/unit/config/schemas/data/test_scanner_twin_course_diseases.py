"""``data.scanner_twin.course.diseases``: its ranges and what a run may not ask of it."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_course_diseases import CourseDiseasesSchema
from tests.unit.data.plane.datasets._twin_items import twin_config


@pytest.mark.parametrize(
    "bad",
    [
        {"stroke": {"reopened_day": [3, 1]}},
        {"stroke": {"ventricle": [0, 1.5]}},
        {"stroke": {"bleeding": {"radius_mm": [0, 1]}}},
        {"tumour": {"bleeding": {"count": [0, 1]}}},
        {"white_matter_disease": {"ml_per_year": [-1, 1]}},
        {"dementia": {"per_year": "slow"}},
        {"multiple_sclerosis": {}},
    ],
)
def test_a_setting_out_of_its_range_is_refused(bad):
    with pytest.raises(ValidationError):
        CourseDiseasesSchema(**bad)


@pytest.mark.parametrize(
    ("patient", "course", "message"),
    [
        ("brain/stroke/acute", {"diseases": {"tumour": {}}}, "no patient class has them"),
        (
            "brain/tumour",
            {"diseases": {"tumour": {"bleeding": {"day": [0, 40]}}}},
            "may leave nothing to bleed",
        ),
    ],
)
def test_a_run_refuses_what_its_patients_cannot_read(patient, course, message):
    with pytest.raises(ValidationError, match=message):
        twin_config(patient, "course", course=course)


def test_an_untreated_tumour_may_bleed_after_the_current_scan():
    course = {"treatments": ["none"], "diseases": {"tumour": {"bleeding": {"day": [0, 40]}}}}
    assert twin_config("brain/tumour", "course", course=course).course.diseases.tumour.bleeding
