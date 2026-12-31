"""The great vessels of a thorax in a served slab: their blood, their diseases and their record. SIMULATED."""

import json
from functools import lru_cache

import pytest
import torch

pytest.importorskip("spectramr_io.aorta_disease", reason="needs a spectramr_io with a thorax")

from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
)
from spectramr.data.plane.datasets._scanner_twin_great_vessels import drawn_vessels
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding
from tests.unit.data.plane.datasets._twin_items import told, twin_config, twin_item

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SLAB = {"partitions": 88, "slice_mm": 3.0}


@lru_cache(maxsize=8)
def _served(
    great="{}", patient="thorax/healthy", device="cpu", phases=1, item="phase_contrast", matrix=64
):
    physics = {"branching": True, "great_vessels": json.loads(great)}
    if item == "phase_contrast":
        row = {"phase_contrast": {
            "heart_phases": phases, "profile": "plug", "volume": SLAB, "vessel_physics": physics,
        }}  # fmt: skip
    else:
        row = {"volume": SLAB, "blood_flow": {"vessels": {"vessel_physics": physics}}}
    config = twin_config(patient, item, matrix=matrix, **row)
    scanner = TwinScanner.for_item(config, serves_kspace=True)
    scanner.device = torch.device(device)
    scanner.encoding = VelocityEncoding(1.5, "four_point_reference", ("x", "y", "z"))
    return twin_item(scanner)


@pytest.mark.parametrize("device", DEVICES)
def test_the_aorta_carries_the_output_of_the_heart(device):
    item = _served(device=device)
    assert item["metadata"]["flow_vessel"] == "thoracic_aorta"
    assert told(item, "blood")["great_vessels"] == {
        "age_years": 45.0, "output_l_min": 5.6, "disease": None,
    }  # fmt: skip
    assert "outlet_mask" not in item
    more = _served('{"output_l_min": [2.8, 2.8]}', device=device)
    torch.testing.assert_close(
        item["volume_flow_ml_s"], 2 * more["volume_flow_ml_s"], rtol=1e-3, atol=0.05
    )


def test_the_arteries_of_the_lungs_flow_in_their_place():
    item = _served('{"tree": "pulmonary_arteries"}')
    assert told(item, "blood")["net"] == "pulmonary_arteries"
    assert not torch.equal(item["vessel_mask"], _served()["vessel_mask"])


def test_both_trees_flow_at_once_as_each_does_alone():
    both = _served('{"tree": "both"}')
    assert told(both, "blood")["net"] == ["thoracic_aorta", "pulmonary_arteries"]
    assert both["metadata"]["flow_vessel"] == "thoracic_aorta"
    aorta, lungs = (
        _served(json.dumps({"tree": n}))["velocity"]
        for n in ("thoracic_aorta", "pulmonary_arteries")
    )
    for one, other in ((aorta, lungs), (lungs, aorta)):
        own = (one != 0).any(0) & (other == 0).all(0)
        assert own.sum() > 500
        gap = (both["velocity"] - one).abs() * own
        assert gap.amax() < 0.02 * one.abs().amax()


def test_a_sick_aorta_and_a_clot_in_the_lungs_share_a_thorax():
    great = {"tree": "both", "disease": {"name": "dissection_b"}}
    item = _served(
        json.dumps(great), "thorax/pneumonia+pulmonary_embolism", item="volume", matrix=128
    )
    assert set(told(item, "blood")["diseases"]) == {"thoracic_aorta", "pulmonary_arteries"}


def test_an_embolism_narrows_the_side_that_the_patient_has_it_on():
    # Of several diseases, which a magnitude volume serves.
    item = _served(
        '{"tree": "pulmonary_arteries"}',
        "thorax/pneumonia+pulmonary_embolism",
        item="volume",
        matrix=128,
    )
    clot = told(item, "blood")["diseases"]["pulmonary_arteries"]
    assert clot["disease"] == "pulmonary_embolism"
    assert clot["perfusion"][clot["side"]] < 1 < sum(clot["perfusion"].values())


@pytest.mark.parametrize("name", ["dissection_b", "bicuspid_valve"])
def test_a_disease_of_the_aorta_moves_its_blood(name):
    item, plain = _served(json.dumps({"disease": {"name": name}})), _served()
    assert told(item, "blood")["great_vessels"]["disease"]["name"] == name
    assert told(item, "blood")["diseases"]["thoracic_aorta"]["disease"] == name
    assert float((item["velocity"] - plain["velocity"]).abs().amax()) > 0.1


def test_blood_of_the_arch_turns_and_no_other_blood_does():
    item, plain = _served('{"helix": 0.5}'), _served()
    assert float((item["velocity"] - plain["velocity"]).abs().amax()) > 0.02
    moved = (item["volume_flow_ml_s"] - plain["volume_flow_ml_s"]).abs()
    assert moved[:, :60].amax() < 0.1  # below the arch
    assert moved.amax() < 0.1 * plain["volume_flow_ml_s"].abs().amax()


def test_the_beat_arrives_later_down_the_aorta():
    late, plain = (_served(g, phases=2) for g in ('{"pulse_wave": true}', "{}"))
    assert not torch.equal(late["volume_flow_ml_s"], plain["volume_flow_ml_s"])


def test_a_magnitude_volume_has_the_same_aorta():
    record = told(_served(item="volume"), "blood")
    assert record["net"] == "thoracic_aorta" and record["great_vessels"]["output_l_min"] == 5.6


def test_a_share_of_the_patients_is_ill_and_the_draws_repeat():
    great = {"disease": {"name": "dissection_a", "share": 0.5}, "age_years": [30, 80]}
    physics = ScannerTwinVesselPhysicsSchema(branching=True, great_vessels=great)
    drawn = [drawn_vessels(physics, "thorax", s) for s in range(40)]
    assert drawn == [drawn_vessels(physics, "thorax", s) for s in range(40)]
    assert 8 < sum(d.disease is None for d in drawn) < 32
    assert all(d.severity == 0 for d in drawn if d.disease is None)
    assert len({d.age_years for d in drawn}) == 40
    assert drawn_vessels(ScannerTwinVesselPhysicsSchema(branching=True), "abdomen", 3) is None
