"""The nets, diseases and added flows of ``vessel_physics`` in a served 4-D flow item. All data is
SIMULATED."""

import copy
import json
from functools import lru_cache
from typing import Any

import pytest
import torch

pytest.importorskip(
    "spectramr_io.vessel_separation", reason="needs a spectramr_io with diseases of arteries"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_blood as blood
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
PC = {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4.0, "flip_deg": 15}
#: Matrix, field of view and slab in which the net of each anatomy fits.
GRID = {
    "neck": (64, 160.0, {"partitions": 16, "slice_mm": 2.0}),
    "abdomen": (64, 224.0, {"partitions": 16, "slice_mm": 2.5}),
}
SAC = {
    "part": "aorta", "at_mm": 148.0, "direction": [0, -1, 0], "dome_mm": [30, 30], "neck_mm": [16, 16]
}  # fmt: skip
FORK = {"part": "carotid_left.internal", "parent": "carotid_left.common", "strength": 1.6}
JET = {
    "vessel": "carotid_left.internal",
    "narrowing": [0.4, 0.4],
    "centre_mm": 10.0,
    "length_mm": 14,
}


def _config(physics, *, anatomy="neck", protocol=None, fine=False, **block):
    n, fov, slab = GRID[anatomy]
    if fine:  # what a narrowed carotid artery needs
        n, slab = 72, slab | {"layers_per_partition": 2}
    if physics is not None:
        block["vessel_physics"] = physics
    row: dict[str, Any] = {
        "matrix": n, "fov_mm": {anatomy: fov}, "n_coils": 2, "item": "phase_contrast",
        "patients": [f"{anatomy}/healthy"], "protocols": {"pc": PC | (protocol or {})}, "protocol_of": {anatomy: ["pc"]},
        "scanners": {"a": {"snr0": {anatomy: 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}},
        "phase_contrast": {"heart_phases": 2, "volume": slab} | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


def _item(config, *, patient=3, device="cpu"):
    scanner: Any = TwinScanner.for_item(config, serves_kspace=True)
    scanner.encoding = VelocityEncoding(2.0, "four_point_reference", ("x", "y", "z"))
    scanner.device = torch.device(device)
    [name] = scanner.classes
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class=name, preset="a", patient_seed=patient, item_seed=5,
        coil_seed=1,
    )  # fmt: skip


@lru_cache(maxsize=4)
def _plain(anatomy):
    return _item(_config({"branching": True}, anatomy=anatomy))


def _layers(config, patient=3):
    scanner: Any = TwinScanner.for_item(config, serves_kspace=True)
    scanner.device = torch.device("cpu")
    [name] = scanner.classes
    return scanner.layers(name, patient, "a")


def test_the_carotid_arteries_of_a_neck_fork():
    item = _plain("neck")
    assert item["metadata"]["flow_vessel"] == "carotid_left"
    # One artery below the fork, two above it, on either side.
    mask = item["vessel_mask"].sum((0, 1))
    assert mask[-1] > 1.1 * mask[0] > 0
    record = json.loads(item["metadata"]["blood"])
    assert record["net"] == ["carotid_left", "carotid_right"]
    assert "outlet_mask" not in item
    higher = _layers(_config({"branching": True, "fork_mm": [8, 8]}))
    fork = higher[0].record["vessel_nets"]["carotid_left"].parts["common"].points_mm[-1]
    assert fork[2] == 8.0


def test_a_slice_of_a_neck_has_its_drawn_vessels():
    config = _config(None, volume=None, heart_phases=1, protocol={"te_ms": 7.0, "tr_ms": 12})
    item = _item(config)
    assert item["metadata"]["flow_vessel"] == "carotid_left"
    assert (
        item["velocity"][2].amax() > 0.2 > -0.05 > item["velocity"][2].amin()
    )  # up, and down in the veins


@pytest.mark.parametrize("device", DEVICES)
def test_a_plaque_fills_the_wall_of_a_narrowed_carotid(device):
    config = _config({"branching": True, "plaque": {}}, jet=JET, fine=True)
    item = _item(config, device=device)
    record = json.loads(item["metadata"]["blood"])
    told = record["diseases"]["carotid_left"]["internal_plaque"]
    assert told["narrowing"] == pytest.approx(0.4) and sum(told["volume_mm3"].values()) > 20
    assert record["plaque"] is True and record["stenosis"]["vessel"] == JET["vessel"]
    bare = _item(_config({"branching": True}, jet=JET, fine=True), device=device)
    assert torch.equal(bare["vessel_mask"], item["vessel_mask"])  # the same lumen
    assert not torch.equal(bare["target"], item["target"])
    names = {n for m in _layers(config) for n in m.label_names}
    assert {"plaque_fibrous", "plaque_lipid", "plaque_calcium"} <= names


def test_blood_separates_behind_the_fork_and_no_flow_is_added():
    config = _config({"branching": True, "separation": FORK})
    item, plain = _item(config), _plain("neck")
    moved = (item["velocity"] - plain["velocity"]).abs().amax()
    assert moved > 0.1
    torch.testing.assert_close(
        item["volume_flow_ml_s"], plain["volume_flow_ml_s"], rtol=0.05, atol=0.2
    )


@pytest.mark.parametrize("added", [{}, {"vortex": 0.4}, {"neck_jet": 0.4}])
def test_an_aneurysm_holds_blood_that_an_added_flow_turns(added):
    config = _config({"branching": True, "aneurysm": SAC | added}, anatomy="abdomen")
    item, plain = _item(config), _plain("abdomen")
    record = json.loads(item["metadata"]["blood"])
    assert record["aneurysm"] == {"dome_mm": 30.0, "neck_mm": 16.0}
    assert record["diseases"]["aorta"]["aorta_sac"]["volume_mm3"] > 5000
    sac = (item["vessel_mask"] > 0) & (plain["vessel_mask"] == 0)
    assert sac.sum() > 100
    if added:
        still = _item(_config({"branching": True, "aneurysm": SAC}, anatomy="abdomen"))
        change = (item["velocity"] - still["velocity"])[:, 0][:, sac].norm(dim=0)
        assert float(change.amax()) > 0.05


def test_a_share_of_the_patients_has_the_sac_and_the_rest_keep_their_net():
    config = _config({"branching": True, "aneurysm": SAC | {"share": 0.5}}, anatomy="abdomen")
    row = config.phase_contrast
    ill = [blood.slab_record(config, "abdomen", s)["blood"]["aneurysm"] for s in range(40)]
    assert 8 < sum(v is not None for v in ill) < 32
    healthy = ill.index(None)
    assert not blood.blood_of(row, "abdomen", healthy).added
    parts = _layers(config, healthy)[0].record["vessel_nets"]["aorta"].parts
    assert "aorta_sac" not in parts


def test_a_sac_outside_the_slab_is_refused():
    far = _config({"branching": True, "aneurysm": SAC | {"at_mm": 20.0}}, anatomy="abdomen")
    with pytest.raises(ValueError, match="outside the slab"):
        _layers(far)


def test_a_sac_outside_the_slab_is_refused_at_load_though_the_first_patient_has_none():
    for at_mm, refused in ((20.0, True), (148.0, False)):
        sac = SAC | {"at_mm": at_mm, "share": 1e-6}
        config = _config({"branching": True, "aneurysm": sac}, anatomy="abdomen")
        layers, row = _layers(config, 0), config.phase_contrast
        drawn = blood.blood_of(row, "abdomen", 0)
        if not refused:
            blood.require_resolved(config, layers, drawn, row.volume, "volume")
            continue
        with pytest.raises(ValueError, match=r"volume: .*outside the slab"):
            blood.require_resolved(config, layers, drawn, row.volume, "volume")


def test_blood_turns_about_an_unbranched_vessel():
    swirl = {"swirl": {"vessel": "aorta", "share": 0.5}}
    item, plain = (_item(_config(v, anatomy="abdomen")) for v in (swirl, None))
    across = lambda one: one["velocity"][:2].norm(dim=0).amax()  # noqa: E731
    assert across(item) > 5 * across(plain) + 0.05
    torch.testing.assert_close(item["velocity"][2], plain["velocity"][2], atol=1e-3, rtol=1e-3)
