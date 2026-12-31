"""``item: cine``, ``heart_function`` and the rhythm: what they take, and what they refuse by name."""

import copy
from typing import Any

import pytest

pytest.importorskip("spectramr_io.cine", reason="needs a spectramr_io with cines")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

SSFP = {"family": "balanced_ssfp", "tr_ms": 4.0, "flip_deg": 45, "dwell_us": 4.0, "pulse_ms": 0.6}
GATED = {"ecg_gated": True, "breath_hold": True}
STACK = {"mode": "retrospective", "frames": 20, "target": "labels", "serve": "ed_es"}


def config(cine=(), *, protocol=None, scanner=None, body=None, **over):
    row: dict[str, Any] = {
        "item": "cine", "matrix": 112, "fov_mm": {"heart": 380.0}, "field_t": 1.5,
        "patients": ["heart/healthy"], "cine": None if cine is None else dict(cine),
        "protocols": {"c": SSFP | (protocol or {})}, "protocol_of": {"heart": ["c"]},
        "scanners": {"a": {"snr0": {"heart": 20.0}, "acceleration": 1.0} | (scanner or {})},
        "physiology": {"heartbeat": True, "levels": 6} | (body or {}),
        "heart_function": {"heart/healthy": {}},
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


def test_a_spoiled_cine_takes_eddy_currents():
    spoiled = {"family": "gradient_echo", "te_ms": 2.4, "tr_ms": 6.0}
    assert config(protocol=spoiled, scanner={"errors": {"eddy": [[0.01, 1.0]]}}).cine


def test_a_balanced_cine_remembers_eddy_currents_and_low_fields_when_stepped():
    from spectramr_io import running_slice

    from spectramr.config.schemas.data.scanner_twin_cine import _LOW_FIELD_T, _NEAR_MM

    assert running_slice._LOW_FIELD_T == _LOW_FIELD_T
    both = LOW | {"errors": {"eddy": [[0.01, 1.0]]}}
    assert config({"method": "stepped"}, scanner=both, field_t=0.064).cine.method == "stepped"
    assert config(scanner=LOW, field_t=0.55).cine.method == "steady"
    along = LOW | {"b0_axis": "z"}
    assert running_slice._NEAR_MM == _NEAR_MM
    assert config(scanner=along | {"offset_mm": -20.0}, field_t=0.064)
    assert config({"method": "stepped"}, scanner=along | {"offset_mm": 60.0}, field_t=0.064)
    assert config(scanner=along | {"offset_mm": 60.0}, field_t=1.5)


def test_fresh_blood_is_served_with_every_mode_and_method():
    assert not config().cine.inflow
    for cine in ({}, {"method": "stepped"}):
        assert config(cine | {"inflow": True}).cine.inflow
    gated = {"mode": "retrospective", "inflow": True}
    assert config(gated, protocol=GATED).cine.inflow
    spoiled = {"family": "gradient_echo", "te_ms": 2.4, "tr_ms": 6.0}
    assert config({"inflow": True}, protocol=spoiled).cine.inflow


def test_the_range_of_the_beat_decides_what_fits():
    window = {"mode": "prospective", "frames": 30}
    slow = config(window, protocol=GATED, body={"rr_ms": [1000.0, 1200.0]})
    assert slow.physiology.rr_ms == (1000.0, 1200.0)
    with pytest.raises(ValueError, match="past the shortest beat of 500 ms"):
        config({"mode": "prospective", "frames": 20}, protocol=GATED, body={"rr_ms": [500, 900]})


def test_the_three_ways_to_scan_a_beating_heart_are_served():
    assert config(scanner={"acceleration": 8.0}, body={"breathing": True}).cine.mode == "real_time"
    assert config({"mode": "prospective", "frames": 20}, protocol=GATED | {"gate_ms": 10.0})
    assert config(STACK | {"slices": 14}, protocol=GATED).cine.slices == 14


LOW = {"concomitant": True, "b0_axis": "x"}
INFARCT = {"patients": ["heart/infarct/chronic"]}
AF = {"rhythm": {"kind": "atrial_fibrillation"}}
#: Name, the message, and the arguments of ``config``; the error corpus freezes the same messages.
REFUSED: list[tuple[str, str, dict[str, Any]]] = [
    ("anatomy", "cine scans hearts", {"patients": ["heart/healthy", "brain/healthy"], "protocol_of": {"heart": ["c"], "brain": ["c"]}, "fov_mm": {"heart": 380.0, "brain": 224.0}, "scanners": {"a": {"snr0": {"heart": 20.0, "brain": 20.0}, "acceleration": 1.0}}}),
    ("no_beat", "needs scanner_twin.physiology with a heartbeat", {"body": {"heartbeat": False, "breathing": True}}),
    ("no_truth", "no row for .*heart/infarct/chronic", {"patients": ["heart/healthy", "heart/infarct/chronic"]}),
    ("start_up_gated", "start_up is read by mode: real_time", {"cine": {"mode": "retrospective", "start_up": True}, "protocol": GATED}),
    ("start_up_bent", "start_up is not simulated with concomitant", {"cine": {"start_up": True}, "scanner": {"concomitant": True}}),
    ("views_real_time", "views is read by the gated modes", {"cine": {"views": 4}}),
    ("ed_es_real_time", "ed_es needs a gated mode", {"cine": {"serve": "ed_es"}}),
    ("ed_es_irregular", "ed_es needs a regular heart", {"cine": STACK, "protocol": GATED, "body": AF}),
    ("ed_es_missing", "is at end-diastole", {"cine": STACK | {"mode": "prospective", "frames": 5}, "protocol": GATED}),
    ("family", "item: cine plays", {"protocol": {"family": "spin_echo", "tr_ms": 500, "te_ms": 20, "flip_deg": None, "pulse_ms": None}}),
    ("not_gated", "ecg_gated must be True", {"cine": {"mode": "retrospective"}}),
    ("shots", "shots_per_beat: a cine sets them", {"cine": {"mode": "retrospective"}, "protocol": GATED | {"shots_per_beat": 4}}),
    ("gate_retrospective", "gate_ms is read by cine.mode: prospective", {"cine": {"mode": "retrospective"}, "protocol": GATED | {"gate_ms": 10.0}}),
    ("window", "past the shortest beat", {"cine": {"mode": "prospective", "frames": 30}, "protocol": GATED}),
    ("views_long", "the shortest beat planned for is 100 ms", {"cine": {"mode": "retrospective", "views": 32}, "protocol": GATED, "body": AF}),
    ("comb", "reads a whole comb", {"scanner": {"acceleration": 2.5}}),
    ("gated_comb", "a retrospective cine reads every line", {"cine": {"mode": "retrospective"}, "protocol": GATED, "scanner": {"acceleration": 2.0}}),
    ("scanner_unread", r"does not read \['center_fraction'\]", {"scanner": {"center_fraction": 0.2}}),
    ("motion", "is the pose of one frame", {"scanner": {"errors": {"motion": {"kind": "step", "translation_mm": 2.0}}}}),
    ("eddy", "errors.eddy: .*method: stepped", {"scanner": {"errors": {"eddy": [[0.01, 1.0]]}}}),
    ("low_field", "concomitant .*method: stepped", {"field_t": 0.3, "scanner": LOW}),
    ("low_field_scanner", "concomitant .*method: stepped", {"scanner": LOW | {"field_t": 0.064}}),
    ("low_field_offset", "50 mm from the isocentre.*method: stepped", {"field_t": 0.064, "scanner": {"concomitant": True, "offset_mm": -50.0}}),
    ("low_field_stack", "52 mm from the isocentre.*method: stepped", {"cine": STACK | {"slices": 14}, "protocol": GATED, "field_t": 0.064, "scanner": {"concomitant": True}}),
    ("beat_range", "rr_ms needs 300 <= low", {"body": {"rr_ms": [900.0, 800.0]}}),
    ("breath_unread", "breath_s is read with breathing: true", {"body": {"breathing": False, "breath_s": [3.0, 4.0]}}),
    ("stepped_spoiled", "stepped plays balanced_ssfp", {"cine": {"method": "stepped"}, "protocol": {"family": "gradient_echo", "te_ms": 2.4, "tr_ms": 6.0}}),
    ("stepped_start_up", "start_up is read by method: steady", {"cine": {"method": "stepped", "start_up": True}}),
    ("inflow_of_none", "moves the blood; scanner_twin.heart_function has no row", {"cine": {"inflow": True}, "heart_function": None}),
    ("wall_of_none", "moves the muscle; scanner_twin.heart_function has no row", {"cine": {"wall_history": True}, "heart_function": None}),
    ("inflow_start_up", "cine.inflow is that of a scan that has run", {"cine": {"inflow": True, "start_up": True}}),
    ("gap", "slice_gap_mm is read with slices", {"cine": STACK | {"slice_gap_mm": 2.0}, "protocol": GATED}),
    ("stack_of_frames", "slices above 1 needs serve", {"cine": {"slices": 4}}),
    ("play_by_tissue", "play_sum: tissues is not read by item: cine", {"play_sum": "tissues"}),
    ("r2_prime_named", "r2_prime: assumed is read by item: .*, not by cine", {"r2_prime": "assumed"}),
    ("r2_prime_table", "r2_prime is read by item: .*, not by cine", {"r2_prime": {}}),
    ("stack_short", "slices cover", {"cine": STACK | {"slices": 6}, "protocol": GATED}),
    ("function_of_none", "names no heart", {"heart_function": {"heart/infarct": {}}}),
    ("function_of_health", "are read by an infarct", {"heart_function": {"heart/healthy": {"wall_motion": "akinetic"}}}),
    ("function_order", "needs low < high", {"heart_function": {"heart/healthy": {"wall": [1.2, 0.8]}}}),
    ("function_range", "scanner_twin.heart_function .heart/healthy.: ", {"heart_function": {"heart/healthy": {"cavity": 3.0}}}),
    ("gate_ungated", "is the delay of an ecg_gated scan", {"protocol": {"gate_ms": 10.0}}),
    ("triggers_ungated", "are errors of a gate", {"body": {"missed_triggers": 0.1}}),
    ("rhythm_still", "need heartbeat: true", {"body": AF | {"heartbeat": False, "breathing": True}}),
    ("rhythm_averages", "irregular heart is not simulated over the averages", {"item": "scan", "cine": None, "body": AF, "protocol": {"averages": 2}}),
    ("rhythm_option", "physiology.rhythm: ", {"body": {"rhythm": {"kind": "ectopic", "options": {"speed": 1.0}}}}),
]  # fmt: skip


@pytest.mark.parametrize(
    ("message", "given"), [v[1:] for v in REFUSED], ids=[v[0] for v in REFUSED]
)
def test_what_a_cine_does_not_simulate_is_refused_by_name(message, given):
    with pytest.raises(ValueError, match=message):
        config(**given)
