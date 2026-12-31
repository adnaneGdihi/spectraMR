"""``data.scanner_twin.spin_physics``: what it takes and refuses. SIMULATED."""

import copy

import pytest

pytest.importorskip("spectramr_io.spin_physics", reason="needs a spectramr_io with spin physics")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_spin import ScannerTwinSpinPhysicsSchema

EXCHANGE = {"pools": {"kind": "exchange", "solutes": []}}
FIBRES = {"pools": {"kind": "fibres"}}
MOTION = {"motion": {"kind": "drift", "translation_mm": 1.0, "rotation_deg": 0.5}}
LABEL = {"tr_ms": 4500, "te_ms": 20, "asl": "label", "asl_label_s": 1.8, "asl_delay_s": 1.8}


def twin(spin, *, scanner=None, protocol=None, patient="brain/healthy", **over):
    anatomy = patient.split("/")[0]
    row = {
        "matrix": 32, "patients": [patient], "protocol_of": {anatomy: ["p"]},
        "protocols": {"p": {"tr_ms": 500, "te_ms": 15} | (protocol or {})},
        "scanners": {"a": {"snr0": {anatomy: 100.0}} | (scanner or {})}, **over,
    }  # fmt: skip
    if spin is not None:
        row["spin_physics"] = spin
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


def test_it_is_off_and_unstated_by_default():
    assert twin(None).spin_physics is None
    assert "spin_physics" not in stated(twin(None))
    assert stated(twin(FIBRES))["spin_physics"]["pools"]["kind"] == "fibres"


@pytest.mark.parametrize(
    "spin",
    [
        EXCHANGE,
        FIBRES,
        {"pools": {"kind": "perfused", "fraction": 0.05}},
        {"pools": {"kind": "tensor"}},
    ],
)
def test_the_library_takes_each_kind_of_pools(spin):
    assert twin(spin).spin_physics.pools.kind == spin["pools"]["kind"]


def test_an_adc_is_a_mean_beside_fibres_and_tensors_alone():
    row = ScannerTwinSpinPhysicsSchema
    assert row(**FIBRES).mean_diffusivity and not row(**EXCHANGE).mean_diffusivity
    assert not row(follow_motion=True).mean_diffusivity


def test_a_followed_patient_may_leave_the_slice():
    errors = {"motion": MOTION["motion"] | {"through_plane": True}}
    assert twin({"follow_motion": True}, scanner={"errors": errors}).spin_physics.follow_motion
    with pytest.raises(ValueError, match="through_plane is read by item: volume"):
        twin(None, scanner={"errors": errors})


def _row(spin, **over):
    return {"spin": spin} | over


REFUSED = {
    "sets nothing": _row({}),
    "play_sum: tissues": _row(FIBRES, play_sum="tissues"),
    "scan_sum: separable": _row(FIBRES, scan_sum="separable"),
    "scanners.a.concomitant": _row(FIBRES, scanner={"concomitant": True}),
    "scanners.a.errors.gradient_nonlinearity": _row(
        FIBRES, scanner={"errors": {"gradient_nonlinearity": {}}}
    ),
    "gradient_delay_us or eddy with pools that exchange": _row(
        EXCHANGE, scanner={"errors": {"gradient_delay_us": [1, 0, 0]}}
    ),
    "gradient_delay_us or eddy with blood or a patient": _row(
        {"follow_motion": True}, scanner={"errors": MOTION | {"gradient_delay_us": [1, 0, 0]}}
    ),
    "errors.motion without follow_motion": _row(FIBRES, scanner={"errors": MOTION}),
    "no scanner has errors.motion": _row({"follow_motion": True}),
    "turns by at most 2": _row(
        {"follow_motion": True},
        scanner={"errors": {"motion": MOTION["motion"] | {"rotation_deg": 3.0}}},
    ),
    "fat_suppression as a pulse": _row(FIBRES, protocol={"fat_suppression": {}}),
    "labelled_blood without a protocol with asl": _row({"labelled_blood": {}}),
    "blood_history without blood_flow": _row({"blood_history": {}}),
    "blood_flow without blood_history": _row(
        EXCHANGE, patient="heart/healthy", blood_flow={}
    ),
    "diffusion_tensor beside pools: fibres": _row(
        FIBRES, diffusion_tensor=True, protocol={"b_value": 500, "tr_ms": 4000, "te_ms": 90}
    ),
    "ivim beside pools: perfused": _row(
        {"pools": {"kind": "perfused"}}, ivim={},
        protocol={"b_value": 500, "tr_ms": 4000, "te_ms": 90},
    ),
    "axon_radius_um": _row({"pools": {"kind": "fibres", "axon_radius_um": 3.0}}),
    "protocols.p.pulses.transmit": _row(
        EXCHANGE, protocol={"family": "gradient_echo", "flip_deg": 30, "pulses": {"transmit": {}}}
    ),
    "family: multislice_gradient_echo": _row(
        EXCHANGE, item="volume", volume={"partitions": 4, "slice_mm": 6.0, "imaging": "engine"},
        protocol={"family": "multislice_gradient_echo", "flip_deg": 30, "pulses": {}},
    ),
}  # fmt: skip


BLEED = {"haematoma": {"age_days": [1, 1], "radius_mm": [8, 8]}}
#: Options about the patient that the engine, or the values of the pools, do not cover.
OF_THE_PATIENT = {
    "magnetic_tissue beside pools: exchange": _row(EXCHANGE, magnetic_tissue={"bleeds": {"brain": BLEED}}),
    r"inserted_lesions \['brain'\] beside pools": _row(
        EXCHANGE, inserted_lesions={"brain": {"kind": "microbleed", "radius_mm": [3, 3]}}
    ),
    "fibres beside pools: fibres": _row(
        FIBRES, fibres={}, protocol={"b_value": 500, "tr_ms": 4000, "te_ms": 90}
    ),
    "implants on blood or a patient that moves": _row(
        {"follow_motion": True}, implants={"brain": {"kind": "screw", "at_mm": [0, 0, 0]}},
        scanner={"errors": MOTION},
    ),
}  # fmt: skip


@pytest.mark.parametrize("message", OF_THE_PATIENT)
def test_patients_whose_spins_have_no_values_are_refused_by_name(message):
    with pytest.raises(ValueError, match=message):
        twin(**OF_THE_PATIENT[message])


def test_other_inserted_lesions_exchange():
    lesion = {"brain": {"kind": "tumour_core", "radius_mm": [8, 8]}}
    assert twin(EXCHANGE, inserted_lesions=lesion).inserted_lesions


@pytest.mark.parametrize("message", REFUSED)
def test_what_the_engine_does_not_serve_is_refused_by_name(message):
    with pytest.raises(ValueError, match=message):
        twin(**REFUSED[message])


def test_labelled_blood_needs_a_field_with_a_t1_of_blood():
    session = {
        "item": "session", "protocol_of": {"brain": ["c", "l"]},
        "protocols": {"c": LABEL | {"asl": "control"}, "l": LABEL},
    }  # fmt: skip
    assert twin({"labelled_blood": {}}, **session).spin_physics.labelled_blood
    with pytest.raises(ValueError, match="a blood T1 is held for"):
        twin({"labelled_blood": {}}, field_t=0.55, **session)


def test_a_patient_who_breathes_is_refused_beside_pools():
    with pytest.raises(ValueError, match="physiology beside"):
        twin(FIBRES, patient="heart/healthy", physiology={})


@pytest.mark.parametrize("item", ["phase_contrast", "series", "cine", "course", "saturation"])
def test_other_kinds_of_item_do_not_read_it(item):
    from spectramr.config.schemas.data.scanner_twin_kinds import item_refusal

    refusal = item_refusal("spin_physics", ["scanner_twin.spin_physics"], item)
    assert f"not by {item}" in str(refusal)
