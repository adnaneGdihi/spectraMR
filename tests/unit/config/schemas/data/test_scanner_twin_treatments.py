"""``data.scanner_twin.course``: treatment schedules, doses and when a treatment begins."""

import pytest

from spectramr.config.schemas.data.scanner_twin_course import ScannerTwinCourseSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_treatments import (
    TREATMENTS,
    TreatmentValuesSchema,
    library_treatment,
)

library = pytest.importorskip("spectramr_io.patient_treatments")


def test_every_treatment_is_the_library_s_with_the_values_that_were_set():
    values = TreatmentValuesSchema(
        radiotherapy={"fractions": 15, "dose_gy": 2.67, "clearance_days": 20.0},
        surgery={"margin_mm": 5},
    )
    assert library_treatment("none", 1.0, values) is None
    assert library_treatment("radiotherapy", 41.0, values) == library.Radiotherapy(
        41.0, 15, 2.67, clearance_days=20.0
    )
    assert library_treatment("surgery", 41.0, values) == library.Surgery(41.0, 5)
    assert library_treatment("chemotherapy", 41.0, values) == library.Chemotherapy(41.0)
    both = library_treatment("chemoradiotherapy", 41.0, values)
    assert both == (
        library.Radiotherapy(41.0, 15, 2.67, clearance_days=20.0),
        library.Chemotherapy(41.0),
    )


def test_the_defaults_and_the_digest_of_a_course_did_not_change():
    course = ScannerTwinCourseSchema()
    assert course.treatments == ["none", "radiotherapy", "chemotherapy", "surgery"]
    assert TREATMENTS[:4] == tuple(course.treatments)
    assert set(stated(course)) == {"now_days", "interval_days", "seed_start_day", "treatments"}


@pytest.mark.parametrize(
    ("course", "named"),
    [
        (
            {"treatment_values": {"surgery": {"margin_mm": 5}}, "treatments": ["none"]},
            r"\['surgery'\]",
        ),
        (
            {"treatment_values": {"chemotherapy": {"cycle_days": 2}}},
            "values.chemotherapy: .*schedule",
        ),
        ({"treatment_values": {"chemotherapy": {"dose_gy": 2}}}, "dose_gy"),
        ({"treatment_start_days": 30.0}, "treatment_start_days 30 is not before"),
    ],
)
def test_values_that_would_not_be_read_are_refused(course, named):
    with pytest.raises(ValueError, match=named):
        ScannerTwinCourseSchema(**course)


def test_a_combined_treatment_reads_the_values_of_its_parts():
    values = {"chemotherapy": {"cycles": 3}}
    row = ScannerTwinCourseSchema(treatments=["none", "chemoradiotherapy"], treatment_values=values)
    assert stated(row)["treatment_values"]["chemotherapy"]["cycles"] == 3
