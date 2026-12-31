"""``data.scanner_twin.physiology``, ``blood_flow`` and gas: every knob is read, or refused by name."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_physiology import filling_of

GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15}


def _config(anatomy="heart", protocol=None, **kw):
    return ScannerTwinConfigSchema(
        patients=[f"{anatomy}/healthy"],
        protocols={"gre": GRE | (protocol or {})},
        protocol_of={anatomy: ["gre"]},
        **kw,
    )


def test_the_heart_takes_both_motions_and_everything_is_off_by_default():
    plain = _config()
    assert plain.physiology is None and plain.susceptibility is False
    assert plain.blood_flow is None and plain.susceptibility_dephasing is False
    assert not (plain.protocols["gre"].ecg_gated or plain.protocols["gre"].breath_hold)
    held = _config(protocol={"ecg_gated": True, "breath_hold": True}, physiology={})
    assert (held.physiology.breathing, held.physiology.heartbeat) == (True, True)
    assert ScannerTwinConfigSchema.model_validate(held.model_dump()) == held


@pytest.mark.parametrize(
    ("anatomy", "protocol", "extra", "message"),
    [
        ("abdomen", {}, {"physiology": {}}, "heartbeat: none of the anatomies"),
        ("brain", {}, {"physiology": {"heartbeat": False}}, "breathing: none of the anatomies"),
        ("heart", {}, {"physiology": {"breathing": False, "heartbeat": False}}, "moves nothing"),
        ("heart", {"ecg_gated": True}, {}, "gre.ecg_gated takes away the heartbeat"),
        ("heart", {"breath_hold": True}, {"physiology": {"breathing": False}}, "gre.breath_hold"),
        ("abdomen", {"ecg_gated": True}, {"physiology": {"heartbeat": False}}, "gre.ecg_gated"),
        ("heart", {"shots_per_beat": 8}, {"physiology": {}}, "shots_per_beat is read by"),
        ("heart", {}, {"physiology": {"levels": 1}}, "levels"),
        ("brain", {}, {"blood_flow": {}}, "has blood"),
        ("heart", {}, {"blood_flow": {"profile": "turbulent"}}, "profile"),
        ("heart", {}, {"blood_flow": {"velocity_cm_s": 20}}, "velocity_cm_s"),
        ("heart", {}, {"blood_flow": {"systolic_cm_s": -1}}, "systolic_cm_s"),
        ("heart", {}, {"blood_flow": {"inflow": False, "velocity_phase": False}}, "no effect on"),
        ("heart", {}, {"blood_flow": {"direction": [0, 0, 0]}}, "must not be zero"),
        ("heart", {}, {"susceptibility_dephasing": True}, "needs susceptibility"),
    ],
)
def test_a_knob_nothing_would_read_is_refused(anatomy, protocol, extra, message):
    with pytest.raises(ValidationError, match=message):
        _config(anatomy, protocol, **extra)


GATED = {"ecg_gated": True, "breath_hold": True}


@pytest.mark.parametrize(
    ("protocol", "body", "message"),
    [
        (GATED, {"filling": "early_and_atrial"}, "set physiology.target_phase: gate"),
        ({}, {"target_phase": "gate"}, "gate needs ecg_gated: true"),
        (GATED, {"target_phase": "gate", "missed_triggers": 0.1}, "gate needs a regular heart"),
        ({}, {"heartbeat": False, "target_phase": "gate"}, "target_phase is read with heartbeat"),
        ({}, {"heartbeat": False, "filling": "one_wave"}, "filling is read with heartbeat"),
        (GATED, {"filling": "slow"}, "filling"),
    ],
)
def test_a_target_of_another_state_than_the_input_is_refused(protocol, body, message):
    with pytest.raises(ValidationError, match=message):
        _config(protocol=protocol, physiology=body)


def test_the_filling_follows_the_item_unless_it_is_stated():
    assert filling_of(_config(protocol=GATED, physiology={})) == "one_wave"
    body = {"filling": "early_and_atrial", "target_phase": "gate"}
    assert filling_of(_config(protocol=GATED, physiology=body)) == "early_and_atrial"
    # A scan that no gate holds takes either: its input averages over the beat.
    assert filling_of(_config(physiology={"filling": "early_and_atrial"})) == "early_and_atrial"


def test_the_gate_is_the_target_of_a_single_scan_alone():
    with pytest.raises(ValidationError, match="read by item: scan, not by session"):
        ScannerTwinConfigSchema(
            patients=["heart/healthy"],
            protocols={"a": GRE | GATED, "b": GRE | GATED | {"flip_deg": 5}},
            protocol_of={"heart": ["a", "b"]},
            item="session",
            physiology={"target_phase": "gate"},
        )


def test_the_stack_kind_does_not_take_a_moving_patient():
    with pytest.raises(
        ValidationError, match="physiology is read by item: scan, session, volume, cine, not by stack"
    ):
        ScannerTwinConfigSchema(
            patients=["heart/healthy"],
            protocols={"a": GRE, "b": GRE | {"flip_deg": 5}},
            protocol_of={"heart": ["a", "b"]},
            item="stack",
            neighbor_slices=1,
            physiology={},
        )
