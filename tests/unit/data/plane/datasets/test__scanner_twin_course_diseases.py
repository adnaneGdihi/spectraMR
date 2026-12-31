"""``data.scanner_twin.course.diseases`` in the served item. All data is SIMULATED."""

import pytest
import torch

from spectramr.data.plane.datasets import _scanner_twin_course_diseases as module
from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

#: Three visits at fixed days, so that only the disease differs between two items.
DAYS = {"treatments": ["none"], "now_days": [40, 40], "interval_days": [90, 90]}


def _item(patient, *, device="cpu", matrix=64, days=None, **diseases):
    course = DAYS | (days or {}) | ({"diseases": diseases} if diseases else {})
    return twin_item(twin_scanner(patient, "course", course=course, matrix=matrix, device=device))


def _area(item, visit):
    return float(item[f"lesion_{visit}"].sum())


@pytest.mark.parametrize("patient", ["brain/tumour", "brain/stroke/acute"])
def test_blood_enters_the_lesion_on_its_day(patient):
    plain = _item(patient)
    row = {"bleeding": {"day": [20, 20], "radius_mm": [6, 6]}}
    bled = _item(patient, **{patient.split("/")[1]: row})
    assert torch.equal(plain["maps_before"], bled["maps_before"])
    # More than 1 ms of T2: the day of the bleeding also adds a step to the growth.
    changed = (plain["maps_now"] - bled["maps_now"])[1:2].abs() > 1.0
    assert changed.any() and bool((bled["lesion_now"][changed] > 0).all())


def test_a_share_of_the_patients_bleeds():
    row = {"tumour": {"bleeding": {"share": 0.5}}}
    course = DAYS | {"diseases": row}
    scanner = twin_scanner("brain/tumour", "course", course=course, matrix=32)
    plain = twin_scanner("brain/tumour", "course", course=DAYS, matrix=32)
    same = [
        torch.equal(twin_item(scanner, seed=s)["input"], twin_item(plain, seed=s)["input"])
        for s in range(8)
    ]
    assert 0 < sum(same) < 8


def test_an_artery_that_opens_again_leaves_a_smaller_infarct():
    early = _item("brain/stroke/acute", stroke={"reopened_day": [0.1, 0.1]})
    assert _area(early, "now") < _area(_item("brain/stroke/acute"), "now")


def test_the_ventricle_takes_the_room_of_lost_tissue():
    plain = _item("brain/stroke/acute")
    wide = _item("brain/stroke/acute", stroke={"ventricle": [1, 1]})
    assert torch.equal(plain["maps_before"], wide["maps_before"])
    assert not torch.equal(plain["maps_later"], wide["maps_later"])


def test_an_infarct_stays_in_the_territory_of_its_artery():
    free, held = (
        module.disease_states(
            scanner.config, "brain/stroke/acute", scanner.render("brain/stroke/acute", 4),
            (0.0, 5.0), seed=4, treatment=None, growth={},
        )[1]
        for scanner in (
            twin_scanner("brain/stroke/acute", "course", course=DAYS | extra, matrix=64)
            for extra in ({}, {"diseases": {"stroke": {"within_territory": True}}})
        )
    )  # fmt: skip
    assert "options" not in free.record["course"]
    assert held.record["course"]["options"]["territory"] == "own"


def test_white_matter_disease_grows_at_its_rate():
    def grown(rate):
        item = _item(
            "brain/white_matter_disease", matrix=128, white_matter_disease={"ml_per_year": rate}
        )
        return _area(item, "later") - _area(item, "before")

    assert grown([20, 20]) > grown([5, 5]) > 0


def test_a_dementia_loses_tissue_at_its_pace_and_marks_no_lesion():
    years = {"now_days": [365, 365], "interval_days": [730, 730]}

    def lost(**row):
        item = _item("brain/dementia/temporal", days=years, dementia=row)
        assert _area(item, "later") == 0
        return float((item["maps_later"] - item["maps_before"]).abs().sum())

    assert lost(per_year="alzheimer") > lost(per_year="ageing") > 0
    assert lost(per_year=[0, 0]) == 0


def test_a_dementia_past_its_last_severity_is_refused_before_any_scan():
    long = {"interval_days": [3650, 7300], "diseases": {"dementia": {"per_year": [0.05, 0.1]}}}
    config = twin_config("brain/dementia/frontal", "course", course=long)
    with pytest.raises(ValueError, match=r"course.diseases.dementia: .*above 1"):
        require_patients_of(config)


@pytest.mark.parametrize("device", DEVICES)
def test_two_diseases_develop_together(device):
    name = "brain/tumour+stroke/acute"
    both = _item(name, device=device, stroke={"bleeding": {"day": [20, 20]}})
    alone = _item(name, device=device)
    assert torch.equal(both["maps_before"], alone["maps_before"])
    assert not torch.equal(both["maps_now"], alone["maps_now"])
    # The tumour grows by more than the infarct shrinks.
    assert _area(both, "later") > _area(both, "before") > 0
    assert both["treatment"].item() == 0


def test_a_small_lesion_on_large_cells_is_refused_before_any_scan():
    with pytest.raises(ValueError, match="at most 2 mm"):
        twin_scanner("brain/white_matter_disease", "course", course=DAYS, matrix=64)


def _facts(course):
    scanner = twin_scanner("brain/tumour", "course", course=course)
    return optional_facts(scanner.config, scanner)


def test_provenance_holds_the_diseases_only_when_set():
    assert "course" not in _facts(DAYS)
    row = {"tumour": {"bleeding": {"day": [5, 9]}}}
    held = _facts(DAYS | {"diseases": row})["course"]["diseases"]["tumour"]["bleeding"]
    assert tuple(held["day"]) == (5, 9)
