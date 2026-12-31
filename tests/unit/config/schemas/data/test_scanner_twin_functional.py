"""``data.scanner_twin.functional``: what a BOLD run takes and refuses, and the task it declares."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_functional import (
    ScannerTwinFunctionalSchema,
    volume_s,
)
from spectramr.config.schemas.data.scanner_twin_options import LATE, stated
from spectramr.config.schemas.data.scanner_twin_task import degradations

EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 35, "flip_deg": 77, "dwell_us": 4.0}
ROW: dict[str, Any] = {
    "item": "series",
    "matrix": 64,
    "patients": ["brain/healthy"],
    "protocols": {"bold": EPI},
    "protocol_of": {"brain": ["bold"]},
    "scanners": {
        "a": {"snr0": {"brain": 10.0}, "acceleration": 1.0, "b0_hz_max": 20.0, "b1_range": [1, 1]}
    },
    "corrects": ["noise"],
    "functional": {"volumes": 32},
}


def _config(at=(), value=None):
    row = copy.deepcopy(ROW)
    here = row
    for key in at[:-1]:
        here = here.setdefault(key, {})
    if at:
        here[at[-1]] = value
    return ScannerTwinConfigSchema(**row)


def _schedule(onsets, durations, **more):
    return {"kind": "schedule", "conditions": [{"onsets_s": onsets, "durations_s": durations, **more}]}


F, P, S = ("functional",), ("protocols", "bold"), ("scanners", "a")


@pytest.mark.parametrize(
    ("at", "value", "message"),
    [
        ((*F, "volume_count"), 3, "Extra inputs"),
        ((*F, "slice_order"), "random", "interleaved"),
        ((*F, "paradigm"), {"kind": "music"}, "music"),
        ((*F, "paradigm"), {"kind": "blocks", "on_s": 0}, "must be positive"),
        ((*F, "paradigm"), {"kind": "blocks", "on_s": [9, 5]}, "low <= high"),
        ((*F, "paradigm"), {"kind": "blocks", "on_s": 60.0}, "does not hold the 80 s"),
        ((*F, "paradigm"), {"kind": "events", "conditions": 6}, "does not hold the 78 s"),
        ((*F, "paradigm"), {"kind": "rest", "band_hz": [0.1, 0.01]}, "low < high"),
        ((*F, "paradigm"), {"kind": "blocks", "start_s": 50.0}, "does not hold the 70 s"),
        ((*F, "paradigm"), {"kind": "schedule", "conditions": []}, "at least 1 item"),
        ((*F, "paradigm"), _schedule([9.0, 63.0], 2.0), "does not hold the 65 s"),
        ((*F, "paradigm"), _schedule([9.0, 30.0], [2.0]), "1 values for 2 onsets_s"),
        ((*F, "paradigm"), _schedule([9.0], 2.0, weights=[1.0, 2.0]), "2 values for 1 onsets_s"),
        ((*F, "hrf"), {"undershoot_fraction": 1.0}, "less than 1"),
        ((*F, "hrf"), {"length_s": 5.0}, "cuts the response off"),
        ((*F, "nuisance"), {"motion": {"walk_mm": 0, "walk_deg": 0, "jerk_rate": 0}}, "moves nothing"),
        ((*F, "nuisance"), {"drift_hz": -1.0}, "low <= high"),
        ((*F, "nuisance"), "all", "typical"),
        (("patients",), ["knee/healthy"], "brain only"),
        (("corrects",), None, "must name what the target lacks"),
        ((*P, "flip_deg"), None, "needs flip_deg"),
        ((*P, "dummies"), 4, "does not read"),
        ((*P, "family"), "spin_echo", "spin_echo"),
        (("scan_sum",), "separable", "scan_sum"),
        ((*S, "center_fraction"), 0.2, "center_fraction"),
        ((*S, "acceleration"), 4.0, "acceleration is read by item"),
        ((*S, "errors"), {"motion": {"kind": "step", "translation_mm": 1.0, "rotation_deg": 1.0}},
         "motion"),
    ],
)  # fmt: skip
def test_what_a_run_does_not_read_or_hold_is_refused(at, value, message):
    _config()
    with pytest.raises(ValueError, match=message):
        _config(at, value)


def test_rest_has_no_response_to_shape():
    row = copy.deepcopy(ROW)
    row["functional"] = {"volumes": 32, "paradigm": {"kind": "rest"}, "hrf": {"response_delay_s": 5}}
    with pytest.raises(ValueError, match=r"functional\.hrf is not read by paradigm rest"):
        ScannerTwinConfigSchema(**row)
    kept = stated(_config().functional)
    assert "hrf" not in kept and "start_s" not in kept["paradigm"]


def test_rest_sets_its_own_regions():
    row = copy.deepcopy(ROW)
    row["functional"] = {"volumes": 32, "paradigm": {"kind": "rest"}}
    ScannerTwinConfigSchema(**row)
    row["functional"]["regions"] = 3
    with pytest.raises(ValueError, match="regions is not read by paradigm rest"):
        ScannerTwinConfigSchema(**row)


@pytest.mark.parametrize(
    ("nuisance", "named"),
    [
        (None, {"b0", "noise"}),
        ({"drift_percent": [0.0, 1.0]}, {"b0", "noise", "drift"}),
        ({"cardiac_b0_hz": 0.2}, {"b0", "noise", "physiology"}),
        ({"motion": {}}, {"b0", "noise", "motion"}),
        ("typical", {"b0", "noise", "drift", "physiology", "motion"}),
    ],
)
def test_the_task_names_what_is_on_and_nothing_else(nuisance, named):
    row = copy.deepcopy(ROW)
    row["functional"]["nuisance"] = nuisance
    row["corrects"] = sorted(named)
    config = ScannerTwinConfigSchema(**row)
    found = degradations(config, config.scanners["a"])
    assert set(found["input_only"]) == named and not found["input_and_target"]
    row["corrects"] = ["b0"]
    config = ScannerTwinConfigSchema(**row)
    found = degradations(config, config.scanners["a"])
    assert found["input_only"] == ["b0"] and set(found["input_and_target"]) == named - {"b0"}
    for absent in {"drift", "physiology", "motion", "eddy", "undersampling"} - named:
        row["corrects"] = [*sorted(named), absent]
        with pytest.raises(ValueError, match="which no scanner puts in the input alone"):
            ScannerTwinConfigSchema(**row)


def test_the_time_of_a_volume():
    assert volume_s(_config(), _config().protocols["bold"]) == 2.0
    row = copy.deepcopy(ROW)
    row["protocols"]["bold"] = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 30, "flip_deg": 12}
    row["functional"]["slices"] = 2
    config = ScannerTwinConfigSchema(**row)
    assert volume_s(config, config.protocols["bold"]) == pytest.approx(2 * 64 * 0.04)


def test_the_option_stays_out_of_every_other_plan():
    """``LATE``: a plan digest holds the field only where it is set."""
    field = ScannerTwinConfigSchema.model_fields["functional"]
    assert field.json_schema_extra == LATE and field.default is None
    assert ScannerTwinFunctionalSchema().paradigm.kind == "blocks"


def test_an_eddy_current_without_amplitude_is_no_task():
    row = copy.deepcopy(ROW)
    row["corrects"] = ["eddy"]
    row["scanners"]["a"]["errors"] = {"eddy": [[0.02, 10.0]]}
    config = ScannerTwinConfigSchema(**row)
    assert degradations(config, config.scanners["a"])["input_only"] == ["eddy"]
    row["scanners"]["a"]["errors"] = {"eddy": [[0.0, 10.0]]}
    with pytest.raises(ValueError, match="which no scanner puts in the input alone"):
        ScannerTwinConfigSchema(**row)


def test_a_receive_field_is_no_task_of_a_series():
    row = copy.deepcopy(ROW)
    row["scanners"]["a"] |= {"coils": {"kind": "loop_ring"}, "field_t": 1.5}
    config = ScannerTwinConfigSchema(**row)
    found = degradations(config, config.scanners["a"])
    assert "receive_bias" not in found["input_only"] + found["input_and_target"]
