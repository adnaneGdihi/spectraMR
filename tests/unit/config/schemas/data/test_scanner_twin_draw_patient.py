"""The ranges of an item's patient."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_draw_patient import PatientDrawSchema


def test_a_block_that_draws_nothing_or_a_reversed_range_is_refused():
    for bad, match in (({}, "draws nothing"), ({"hours": (3.0, 1.0)}, "hours")):
        with pytest.raises(ValueError, match=match):
            PatientDrawSchema.model_validate(bad)


def test_the_slice_through_the_lesion_is_a_draw_of_its_own_and_off_by_default():
    assert PatientDrawSchema.model_validate({"severity": (0.1, 1.0)}).through_lesion is False
    assert PatientDrawSchema.model_validate({"through_lesion": True}).slice_z_mm is None
    with pytest.raises(ValueError, match="through_lesion: every patient is healthy"):
        _config(patients=["brain/healthy"], patients_draw={"through_lesion": True})


def _config(**knobs):
    return ScannerTwinConfigSchema.model_validate({"patients": ["brain/tumour"]} | knobs)


@pytest.mark.parametrize("spread", [0, 0.1, [0.05, 0.05, 0.02, 0.1]])
def test_a_spread_is_one_number_or_one_per_value(spread):
    assert _config(tissue_cv=spread).tissue_cv is not None


@pytest.mark.parametrize("spread", [-0.1, 0.5, float("nan"), [0.1, 0.1], [0.1, 0.1, 0.1, 0.6]])
def test_a_spread_out_of_range_or_of_another_length_is_refused(spread):
    with pytest.raises(ValueError, match="tissue_cv"):
        _config(tissue_cv=spread)


TWO = {name: {"tr_ms": 500, "te_ms": te} for name, te in (("a", 15), ("b", 80))}
STACK = {
    "item": "stack",
    "neighbor_slices": 1,
    "protocols": TWO,
    "protocol_of": {"brain": ["a", "b"]},
}


@pytest.mark.parametrize("knobs", [STACK, {"patients_draw": {"slice_z_mm": [-5, 5]}}])
def test_the_height_of_a_head_is_read_where_a_slice_shows_it(knobs):
    assert _config(head_height_cv=0.05, **knobs).head_height_cv == 0.05


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"head_height_cv": 0.05}, "patients_draw.slice_z_mm"),
        ({"head_height_cv": 0.05, "patients": ["knee/healthy"]}, "none is listed"),
        ({"head_height_cv": 0.0} | STACK, "head_height_cv"),
        ({"head_height_cv": 0.11} | STACK, "head_height_cv"),
        ({"head_height_cv": float("nan")} | STACK, "head_height_cv"),
        ({"head_height_cv": 0.05, "item": "course", "course": {}}, "is read by item: scan"),
    ],
)
def test_a_height_that_nothing_reads_is_refused(knobs, match):
    with pytest.raises(ValueError, match=match):
        _config(**knobs)


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"patients": ["brain/tumour+a/b/c"]}, "is not anatomy/pathology"),
        ({"patients": ["brain/tumour++stroke"]}, "is not anatomy/pathology"),
        (
            {"patients": ["brain/stroke/acute+tumour"], "generators": {"brain/stroke": {}}},
            "generators",
        ),
    ],
)
def test_a_class_of_several_diseases_that_cannot_be_read_is_refused(knobs, match):
    with pytest.raises(ValueError, match=match):
        _config(**knobs)
