"""The blood of a slab: drawn per patient, scanned with its flow, recorded. All data is SIMULATED."""

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.vessel_volume", reason="needs a spectramr_io with slab flow")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_vessels import (
    SLAB_VESSELS_OF,
    ScannerTwinSlabVesselsSchema,
)
from spectramr.data.plane.datasets import _scanner_twin_blood as blood
from spectramr.data.plane.datasets import (
    _scanner_twin_volume,
    scanner_twin,  # noqa: F401  (registers the kinds)
)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind

GRE = {"family": "gradient_echo", "tr_ms": 8, "te_ms": 4.6, "flip_deg": 20, "ideal_spoiling": True}


def _scanner(flow, *, matrix=64, fov=224.0, protocol=None, slice_mm=3.0, partitions=4, errors=None):
    rows: dict[str, Any] = {
        "patients": ["abdomen/healthy"],
        "protocols": {"g": protocol or GRE},
        "protocol_of": {"abdomen": ["g"]},
        "scanners": {"a": {"snr0": {"abdomen": 1e7}, "b0_hz_max": 0.0, "errors": errors}},
        "item": "volume",
        "volume": {"partitions": partitions, "slice_mm": slice_mm},
        "blood_flow": flow,
    }
    config = ScannerTwinConfigSchema(matrix=matrix, fov_mm={"abdomen": fov}, **rows)
    return TwinScanner.for_item(config, serves_kspace=False)


def _item(flow, patient=3, item_seed=5, **kwargs):
    return item_kind("volume").build(
        _scanner(flow, **kwargs), protocol="g", patient_class="abdomen/healthy", preset="a",
        patient_seed=patient, item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


def test_flow_changes_the_blood_of_the_image_and_is_named_in_the_item():
    still, moving = _item(None), _item({"vessels": {"speed_scale": [0.8, 1.2]}})
    a, b = (i["target"] * i["scale"] for i in (still, moving))
    assert (b - a).abs().amax() > 0.2 * a.amax()  # fresh blood is bright
    # The motion shows where the vessels are and along the readout beside them, not in all tissue.
    assert ((b - a).abs() > 0.05 * a.amax()).float().mean() < 0.1
    assert still["metadata"] == {}
    drawn = json.loads(moving["metadata"]["blood"])
    assert drawn["left_out"] == []
    assert set(drawn["vessels_cm_s"]) == set(SLAB_VESSELS_OF["abdomen"])
    assert drawn["stenosis"] is None


@pytest.mark.parametrize(
    ("vessels", "fact"),
    [
        ({"vessel_physics": {"branching": True}}, ("net", "aorta")),
        (
            {
                "jet": {"vessel": "aorta", "narrowing": [0.6, 0.6]},
                "vessel_physics": {"turbulence": True},
            },
            ("turbulence", True),
        ),
    ],
)
def test_a_volume_has_the_vessel_physics_that_it_states(vessels, fact):
    slab = {"partitions": 16, "slice_mm": 2.5}
    plain = {k: v for k, v in vessels.items() if k != "vessel_physics"}
    off, on = (_item({"vessels": v}, **slab) for v in (plain, vessels))
    assert not torch.equal(off["target"] * off["scale"], on["target"] * on["scale"])
    assert json.loads(on["metadata"]["blood"])[fact[0]] == fact[1]
    assert fact[0] not in json.loads(off["metadata"]["blood"])


def test_a_volume_that_moves_with_its_blood_has_the_target_at_rest():
    """The size of a movement is drawn: with this seed it changes the input by a sixth, blood or not."""
    errors = {"motion": {"kind": "step", "translation_mm": 6.0, "rotation_deg": 4.0}}
    change = []
    for flow in ({}, None):
        still, moved = (_item(flow, item_seed=8, errors=e) for e in (None, errors))
        a, b = (i["target"] * i["scale"] for i in (still, moved))
        assert torch.allclose(a, b, atol=1e-5 * float(a.amax()))
        a, b = (i["input"] * i["scale"] for i in (still, moved))
        change.append(float((b - a).norm() / a.norm()))
    assert min(change) > 0.1
    assert change[0] == pytest.approx(change[1], rel=0.4)


def test_the_speeds_and_the_stenosis_are_those_of_the_patient():
    jet = {"vessel": "aorta", "narrowing": [0.3, 0.6], "length_mm": 12.0, "share": 0.5}
    row = ScannerTwinSlabVesselsSchema(speed_scale=(0.7, 1.3), jet=jet)
    drawn = [blood.blood_of(row, "abdomen", seed) for seed in range(40)]
    assert blood.blood_of(row, "abdomen", 7) == drawn[7]
    assert len({d.speeds["aorta"].systolic_cm_s for d in drawn}) == 40
    narrowed = [d.jet for d in drawn if d.jet is not None]
    assert 10 < len(narrowed) < 30
    assert all(0.3 <= j.narrowing <= 0.6 and j.length_mm == 12.0 for j in narrowed)
    # A share does not change the speeds of the patients.
    every = ScannerTwinSlabVesselsSchema(speed_scale=(0.7, 1.3), jet=jet | {"share": 1.0})
    assert [blood.blood_of(every, "abdomen", s).speeds for s in range(5)] == [
        d.speeds for d in drawn[:5]
    ]


def test_a_vessel_of_few_voxels_is_refused_before_any_step():
    with pytest.raises(ValueError, match=r"protocols\.g with blood_flow.*voxels across the vessel"):
        _scanner({}, matrix=48, fov=320.0).full_sequence("abdomen", "g", 3.0)


def test_what_the_library_refuses_is_said_before_any_step(monkeypatch):
    def refuse(*_):
        raise ValueError("volume: not modelled")

    monkeypatch.setattr(_scanner_twin_volume, "ask_library", refuse)
    scanner = _scanner({})
    for _ in range(2):  # a refused sequence is not kept
        with pytest.raises(ValueError, match=r"protocols\.g with blood_flow: volume: not modelled"):
            scanner.full_sequence("abdomen", "g", 3.0)


def test_a_scan_that_starts_too_early_is_refused_before_any_step():
    few = GRE | {"dummies": 1}
    with pytest.raises(ValueError, match=r"with blood_flow: .*dummy repetitions"):
        _scanner({}, protocol=few).full_sequence("abdomen", "g", 3.0)


def test_the_record_of_a_slab_is_empty_without_flow():
    assert blood.slab_record(_scanner(None).config, "abdomen", 1) == {}
    record = blood.slab_record(_scanner({}).config, "abdomen", 1)
    assert record["blood"]["vessels_cm_s"]["aorta"]["systolic"] == 100.0


def test_the_flow_of_a_slab_is_steady_or_gated():
    scanner = _scanner({})
    layers = scanner.volume("abdomen/healthy", 3, None, "a")
    drawn = blood.blood_of(ScannerTwinSlabVesselsSchema(), "abdomen", 3)
    steady = blood.slab_flow(layers, drawn, profile="plug", inflow=True)
    gated = blood.slab_flow(layers, drawn, profile="plug", inflow=True, frames=4)
    assert steady.heartbeat is None and gated.heartbeat is not None and gated.frames == 4
    assert torch.equal(steady.cells, gated.cells)


def test_a_vessel_that_misses_the_slab_is_named():
    config = _scanner({"vessels": {}}).config
    layers: Any = [SimpleNamespace(record={"vessel_paths_left_out": ["vena_cava"]})]
    entry = json.loads(blood.blood_entry(config, "abdomen", 3, layers)["blood"])
    assert entry["left_out"] == ["vena_cava"]


def _brain(jet, partitions=4):
    config = ScannerTwinConfigSchema(
        matrix=160, fov_mm={"brain": 210.0}, item="volume", patients=["brain/healthy"],
        protocols={"g": GRE | {"tr_ms": 12}}, protocol_of={"brain": ["g"]},
        scanners={"a": {"snr0": {"brain": 9.0}}},
        volume={"partitions": partitions, "slice_mm": 1.3},
        blood_flow={"vessels": {"jet": {"share": 0.01} | jet}},
    )  # fmt: skip
    return TwinScanner.for_item(config, serves_kspace=False)


@pytest.mark.parametrize(
    ("jet", "message"),
    [
        ({"vessel": "middle_cerebral_left"}, "at a height of -.* mm, outside the slab from -3.25"),
        ({"vessel": "sagittal_sinus", "centre_mm": 5.0}, "outside the slab"),
        ({"vessel": "sagittal_sinus", "centre_mm": 500.0}, "not on the way of sagittal_sinus"),
        ({"vessel": "anterior_cerebral", "centre_mm": -1.0}, "not on the way"),
    ],
)
def test_a_stenosis_outside_the_slab_is_refused_though_few_patients_have_one(jet, message):
    with pytest.raises(ValueError, match=f"protocols.g with blood_flow: .*{message}"):
        _brain(jet).full_sequence("brain", "g", 1.3)


def test_the_throat_of_a_cerebral_vessel_is_checked_in_every_head():
    """The library draws no head outside those of the check, whichever patient it starts from."""
    twins = pytest.importorskip("spectramr_io.patient_twin")
    axes = torch.tensor([
        twins.render_patient(
            twins.PatientSpec("brain", "healthy", s), matrix=16, fov_mm=210.0, field_t=3.0
        ).record["pial_semi_axes_mm"]
        for s in range(100)
    ])  # fmt: skip
    low, high = axes.amin(0), axes.amax(0)
    factors = torch.tensor(blood._HEADS)
    assert (high * factors.amin() <= low)[:2].all() and (low * factors.amax() >= high)[:2].all()
    assert low[2] == high[2]
    slab = _brain({"vessel": "sagittal_sinus"}, 40).volume("brain/healthy", 0, None, "a")
    blood.require_throat(
        slab, SimpleNamespace(vessel="sagittal_sinus", centre_mm=None), blood._HEADS
    )
