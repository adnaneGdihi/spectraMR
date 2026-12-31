"""Provenance names the options a simulated run used, and only those."""

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_record import draw_facts, optional_facts

LAW = SimpleNamespace(record=lambda: "default law")


def _scanner(measured=None, scans=None):
    generators = SimpleNamespace(default=LAW, record=lambda: "generators")
    return SimpleNamespace(measured=measured, scans=scans, generators=generators)


def test_options_left_off_leave_no_entry():
    assert optional_facts(ScannerTwinConfigSchema(), _scanner()) == {}


@pytest.mark.parametrize("files", [None, {"layout": "cambridge_mrf"}])
def test_measured_people_name_their_growth_law_and_their_files(files):
    measured = SimpleNamespace(layout=SimpleNamespace(record=lambda: files))
    facts = optional_facts(ScannerTwinConfigSchema(), _scanner(measured=measured))
    assert facts == {
        "tumour_growth": "default law",
        **({"measured_layout": files} if files else {}),
    }


def test_scanned_objects_are_named():
    scans = SimpleNamespace(record=lambda: {"object": "frozen"})
    assert optional_facts(ScannerTwinConfigSchema(), _scanner(scans=scans)) == {
        "scanned_objects": {"object": "frozen"}
    }


def test_the_options_of_a_measured_scan_are_named_per_protocol():
    t1w = {"tr_ms": 500, "te_ms": 15, "acquired_lines": 49, "echo_shift": -2.75}
    t2w = {"tr_ms": 4000, "te_ms": 90}
    config = ScannerTwinConfigSchema(
        matrix=64, patients=["brain/healthy"], protocols={"t1w": t1w, "t2w": t2w},
        protocol_of={"brain": ["t1w", "t2w"]},
        scanners={
            "a": {"snr0": {"brain": 9}, "head_offset_mm": {"y": [-3, 13]}},
            "b": {"snr0": {"brain": 9}},
        },
    )  # fmt: skip
    assert optional_facts(config, _scanner()) == {
        "reception": {"t1w": {"acquired_lines": 49, "echo_shift": -2.75}},
        "head_offset_mm": {"a": {"y": [-3.0, 13.0]}},
    }


def test_the_options_of_a_written_sequence_are_named_per_protocol():
    spokes = {
        "family": "radial",
        "tr_ms": 10,
        "te_ms": 4,
        "flip_deg": 15,
        "spokes": 202,
        "pulse_ms": 1,
    }
    config = ScannerTwinConfigSchema(
        patients=["brain/healthy"], protocols={"r": spokes, "s": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={"brain": ["r", "s"]}, r2_prime="off",
    )  # fmt: skip
    want = {"sequence_options": {"r": {"spokes": 202, "pulse_ms": 1.0}}}
    assert optional_facts(config, _scanner()) == want


def test_a_course_is_recorded_where_it_sets_its_treatments():
    protocols = {"s": {"tr_ms": 500, "te_ms": 15}, "t": {"tr_ms": 4000, "te_ms": 90}}
    row = {"protocols": protocols, "protocol_of": {"brain": ["s", "t"]}}
    twin = {"item": "course", "patients": ["brain/tumour"], **row}
    assert optional_facts(ScannerTwinConfigSchema(**twin, course={}), _scanner()) == {}
    values = {"radiotherapy": {"fractions": 15}}
    config = ScannerTwinConfigSchema(**twin, course={"treatment_values": values})
    kept = optional_facts(config, _scanner())["course"]
    assert kept["treatment_values"]["radiotherapy"]["fractions"] == 15


def test_perfect_spoiling_is_named_as_an_assumption():
    config = ScannerTwinConfigSchema(
        patients=["brain/healthy"], protocol_of={"brain": ["a", "b"]},
        protocols={"a": {"tr_ms": 500, "te_ms": 15, "ideal_spoiling": True}, "b": {"tr_ms": 4000, "te_ms": 90}},
    )  # fmt: skip
    facts = optional_facts(config, _scanner())["ideal_spoiling"]
    assert facts["protocols"] == ["a"] and facts["is"].startswith("ASSUMPTION")


def test_the_blood_of_a_slab_is_recorded_per_evaluation_item():
    slab = {
        "item": "volume", "volume": {"partitions": 4}, "patients": ["abdomen/healthy"],
        "protocols": {"g": {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}},
        "protocol_of": {"abdomen": ["g"]}, "scanners": {"a": {"snr0": {"abdomen": 6}}},
    }  # fmt: skip
    drawn = {"blood": {"stenosis": None}}
    views = {"probe": [(None, drawn)], "heldout": []}
    config = ScannerTwinConfigSchema(**slab, blood_flow={"vessels": {"speed_scale": [0.8, 1.2]}})
    facts = draw_facts(config, views)["slab_blood"]
    assert facts["evaluation_items"] == {"probe": [drawn["blood"]], "heldout": []}
    assert facts["vessels"] == {"abdomen": ["aorta", "vena_cava"]}
    assert facts["ranges"]["speed_scale"] == [0.8, 1.2]
    assert "slab_blood" not in draw_facts(ScannerTwinConfigSchema(**slab), views)


def test_a_series_says_that_its_head_takes_the_whole_field_along():
    epi = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77, "dwell_us": 5.0}
    row = {
        "item": "series", "patients": ["brain/healthy"], "matrix": 32, "protocols": {"b": epi},
        "protocol_of": {"brain": ["b"]}, "functional": {"volumes": 32}, "susceptibility": True, "corrects": ["noise"],
        "scanners": {"a": {"snr0": {"brain": 50}, "acceleration": 1.0}},
    }  # fmt: skip
    plain, tissue = (
        optional_facts(ScannerTwinConfigSchema(**row, **own), _scanner())["functional"]
        for own in ({}, {"patient_field": "tissue"})
    )
    assert plain["head_field"].startswith("UPPER ESTIMATE")
    assert "head_field" not in tissue


def test_a_patients_field_and_a_fat_pulse_are_recorded():
    row = {
        "patients": ["abdomen/healthy"], "matrix": 32, "susceptibility": True,
        "protocol_of": {"abdomen": ["p", "s"]}, "scanners": {"a": {"snr0": {"abdomen": 50}}},
    }  # fmt: skip
    gre = {"tr_ms": 60, "te_ms": 5}
    share = gre | {"fat_suppression": 0.9}
    plain = ScannerTwinConfigSchema(**row, protocols={"p": gre, "s": share})
    assert not {"patient_field", "fat_pulse"} & set(optional_facts(plain, _scanner()))
    pulse = gre | {"fat_suppression": {"pulse_ms": 6.0}}
    used = ScannerTwinConfigSchema(
        **row, patient_field="tissue", protocols={"p": pulse, "s": share}
    )
    facts = optional_facts(used, _scanner())
    assert facts["patient_field"] == "tissue"
    assert set(facts["fat_pulse"]) == {"p"} and facts["fat_pulse"]["p"]["pulse_ms"] == 6.0
