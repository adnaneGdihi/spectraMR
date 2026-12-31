"""Pools that differ between patients and a head that moves between images. SIMULATED."""

import json
from typing import Any

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
MT = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
      "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "solutes": [], "target": "bound_fraction"}  # fmt: skip
CEST = {"scan": {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]},
        "train": {"b1_ut": 1.5, "pulse_ms": 500.0}, "solutes": ["amide"], "target": "series"}  # fmt: skip
GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 60}
EPI = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90, "dwell_us": 4.0}
#: Every image has a pose of its own.
MOTION = {"walk_mm": 6.0, "walk_deg": 5.0, "jerk_rate": 0.0}
SPREAD = {"pool_cv": {"white_matter": {"bound_ratio": 0.3}}}


def _scanner(block, corrects=("noise",), device="cpu", patients=("healthy",)):
    row: dict[str, Any] = {
        "item": "saturation", "matrix": 32, "fov_mm": {"brain": 224.0},
        "patients": [f"brain/{p}" for p in patients], "protocol_of": {"brain": ["p"]},
        "protocols": {"p": GRE if block["scan"]["kind"] != "cest" else EPI},
        "scanners": {"a": {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0,
                           "b1_range": [1, 1]}},
        "saturation": block, "corrects": list(corrects),
    }  # fmt: skip
    scanner: Any = TwinScanner.for_item(ScannerTwinConfigSchema(**row), serves_kspace=False)
    scanner.device = torch.device(device)
    return scanner


def _item(scanner, item_seed=5, patient_seed=3):
    return scanner.build(
        "p", preset="a", patient_class=next(iter(scanner.classes)), patient_seed=patient_seed,
        item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


def _levels(item):
    """The bound fractions of the item, without the partly filled voxels at edges."""
    values = item["bound_fraction"][item["bound_fraction"] > 0]
    return torch.unique((values * 1e4).round())


@pytest.mark.parametrize("device", DEVICES)
def test_the_pools_are_those_of_the_patient(device):
    scanner = _scanner(MT | SPREAD, device=device)
    first, again, other = (
        _item(scanner),
        _item(scanner, item_seed=6),
        _item(scanner, patient_seed=4),
    )
    assert torch.equal(first["target"], again["target"])
    assert not torch.equal(first["input"], again["input"])  # its noise
    spread = [json.loads(i["metadata"]["pool_spread"]) for i in (first, again, other)]
    assert spread[0] == spread[1]
    own = [s["patient_values"]["white_matter"]["bound_ratio"] for s in spread]
    assert own[0] != own[2]
    assert spread[0]["pool_cv"] == SPREAD["pool_cv"] and spread[0]["pool_spatial_cv"] is None
    grey = [s["patient_values"]["cortical_grey"]["bound_ratio"] for s in spread]
    assert grey[0] == grey[2]
    # The target holds the value the record states: a voxel of white matter alone has f = r / (1 + r).
    for item, ratio in ((first, own[0]), (other, own[2])):
        away = (item["target"] - ratio / (1 + ratio)).abs()
        assert int((away < 1e-5).sum()) > 30


def test_the_spread_within_a_tissue_reaches_the_target_and_the_images():
    plain = _item(_scanner(MT))
    varied = _item(_scanner(MT | {"pool_spatial_cv": 0.1, "pool_length_mm": 20.0}))
    assert "metadata" in plain and "pool_spread" not in plain["metadata"]
    assert len(_levels(varied)) > len(_levels(plain))
    inside = plain["bound_fraction"] > 0.04
    ratio = varied["bound_fraction"][inside] / plain["bound_fraction"][inside]
    assert 0.03 < float(ratio.std()) < 0.15
    # More bound protons, a larger magnetisation transfer ratio.
    change = (varied["mt_ratio"] - plain["mt_ratio"])[inside]
    assert float(torch.corrcoef(torch.stack((ratio, change)))[0, 1]) > 0.8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [MT | {"target": "series"}, CEST])
def test_the_target_is_at_rest_or_has_the_poses_of_the_input(block, device):
    still = _item(_scanner(block, device=device))
    moving = block | {"motion": MOTION}
    corrected = _item(_scanner(moving, ("noise", "motion"), device))
    shared = _item(_scanner(moving, device=device))
    images = still["input"].shape[0]
    poses = corrected["motion"]
    assert (poses.shape, poses.dtype, poses.device.type) == ((images, 3), torch.float32, device)
    assert not poses[0].any() and poses[1:].any(1).all()
    assert torch.equal(poses, shared["motion"]) and "motion" not in still
    assert torch.equal(corrected["input"], shared["input"])

    def target(item):
        return item["target"] * item["scale"]

    torch.testing.assert_close(target(corrected), target(still), rtol=1e-5, atol=1e-7)
    size = float(still["input"].std())
    # Noise is a millionth of the signal, so what differs is the pose.
    assert float((shared["input"] - shared["target"]).abs().max()) < 1e-3
    assert float((corrected["input"] - corrected["target"])[1:].std()) > 0.05 * size
    assert float((corrected["input"] - corrected["target"])[0].abs().max()) < 1e-3
    for item in (corrected, shared):
        torch.testing.assert_close(item["saturation_weight"], still["saturation_weight"])


def test_a_map_is_of_the_head_at_rest():
    block = MT | {"target": "mt_ratio"}
    still = _item(_scanner(block))
    moved = _item(_scanner(block | {"motion": MOTION}, ("noise", "motion"), patients=("healthy",)))
    torch.testing.assert_close(moved["target"], still["target"])
    inside = still["bound_fraction"] > 0.04
    error = [(i["input_estimate"] - i["target"])[inside].abs().mean() for i in (still, moved)]
    assert error[1] > 2 * error[0]


def test_the_poses_follow_the_seed_of_the_item():
    scanner = _scanner(CEST | {"motion": MOTION})
    first, again, other = (_item(scanner, item_seed=s)["motion"] for s in (5, 5, 6))
    assert torch.equal(first, again) and not torch.equal(first, other)


def test_the_run_records_the_options_in_use_alone():
    plain, varied = (
        _scanner(b)
        for b in (
            MT,
            MT | SPREAD | {"target": "series", "motion": MOTION, "table": "noe_liu_2013"},
        )
    )
    names = {"pool_cv", "pool_spatial_cv", "pool_length_mm", "motion", "draw", "table", "measured"}
    assert not names & set(optional_facts(plain.config, plain)["saturation"])
    record = optional_facts(varied.config, varied)["saturation"]
    assert names & set(record) == {"pool_cv", "motion", "table"}
    assert record["pool_cv"] == SPREAD["pool_cv"] and record["motion"]["walk_mm"] == 6.0


def test_a_cest_scan_says_how_far_its_asymmetry_is_from_people():
    """Of the table in use and the amplitude of the train; a scan without offsets says nothing."""
    block = CEST | {"solutes": ["noe"]}  # codespell:ignore noe
    items = [_item(_scanner(block | more)) for more in ({}, {"table": "noe_liu_2013"})]
    said = [json.loads(i["metadata"]["asymmetry_check"]) for i in items]
    for check in said:
        assert check["quantitative"] is False
        assert check["nearest"]["field_t"] == 3.0 and check["nearest"]["tissue"] == "white_matter"
    assert said[0]["nearest"]["simulated"] != said[1]["nearest"]["simulated"]
    # The table reaches the pools of the scan, not the note alone.
    assert not torch.equal(items[0]["saturation_weight"], items[1]["saturation_weight"])
    assert "asymmetry_check" not in _item(_scanner(MT))["metadata"]
    both = _item(_scanner(block | SPREAD))["metadata"]
    assert set(both) == set(items[0]["metadata"]) | {"pool_spread"}
