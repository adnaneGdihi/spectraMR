"""``blood_flow`` of ``item: volume``: what a slab takes and what it refuses, by name."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_vessels import slab_blood

GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ideal_spoiling": True}
FSE = {
    "family": "fast_spin_echo",
    "tr_ms": 800,
    "te_ms": 40,
    "echo_train": 8,
    "echo_spacing_ms": 10,
}
SPEED = {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30]}


def _config(vessels=None, *, anatomy="abdomen", protocol=None, scanner=None, flow=None, **over):
    blood: dict[str, Any] = {} if vessels is None else {"vessels": vessels}
    row: dict[str, Any] = {
        "item": "volume",
        "volume": {"partitions": 8, "slice_mm": 3.0},
        "patients": [f"{anatomy}/healthy"],
        "protocols": {"g": protocol or GRE},
        "protocol_of": {anatomy: ["g"]},
        "scanners": {"a": {"snr0": {anatomy: 6.0}} | (scanner or {})},
        "blood_flow": blood | (flow or {}),
    }
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


@pytest.mark.parametrize("anatomy", ["heart", "abdomen", "brain"])
def test_a_slab_with_vessels_takes_flow_and_its_vessels_have_defaults(anatomy):
    config = _config(anatomy=anatomy)
    assert slab_blood(config).speed_scale == (1.0, 1.0)
    assert "vessels" not in stated(config.blood_flow)


def test_a_slab_without_the_option_has_no_moving_blood():
    assert slab_blood(_config(blood_flow=None)) is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"anatomy": "knee"}, r"no vessel runs through a slab of \['knee'\]"),
        ({"vessels": {"speeds": {"left_ventricle": SPEED}}}, r"left_ventricle.* are not vessels"),
        ({"vessels": {"jet": {"vessel": "carotid"}}}, "blood_flow.vessels.jet.vessel: 'carotid'"),
        ({"vessels": {"jet": {"vessel": "aorta", "peak_cm_s": [200, 250]}}}, "jet.peak_cm_s"),
        # 8 partitions of 3 mm about the middle of partition 4: from -13.5 to 10.5 mm.
        ({"vessels": {"jet": {"vessel": "aorta", "centre_mm": -13.6}}}, "slab, which reaches from"),
        ({"vessels": {"jet": {"vessel": "aorta", "centre_mm": 10.6}}}, "from -13.5 to 10.5 mm"),
        ({"vessels": {"speed_scale": [1.2, 0.8]}}, "speed_scale needs 0 < low <= high"),
        ({"vessels": {"pulse": 1}}, "pulse"),
        ({"flow": {"diastolic_cm_s": 5}}, r"\['diastolic_cm_s'\] state one velocity for a slice"),
        ({"flow": {"direction": [0, 1, 0]}}, r"\['direction'\] state one velocity"),
        ({"anatomy": "heart", "physiology": {}}, "not simulated with scanner_twin.physiology"),
        ({"protocol": FSE}, "protocols.g.family: fast_spin_echo"),
        ({"scanner": {"errors": {"slice_profile": "played"}}}, "errors.slice_profile"),
        ({"scanner": {"errors": {"motion": {}}}}, "errors.motion"),
    ],
)
def test_what_a_slab_of_flowing_blood_does_not_read_is_refused_by_name(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _config(**kwargs)


def test_a_slice_does_not_take_the_vessels():
    with pytest.raises(ValueError, match=r"blood_flow\.vessels is read by item: volume"):
        _config({}, item="scan", volume=None, protocol=GRE | {"ideal_spoiling": False})
