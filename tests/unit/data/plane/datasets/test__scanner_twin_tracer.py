"""``item: tracer``: a contrast bolus and labelled blood over time, as served. All data is SIMULATED."""

import copy
import json
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.perfusion_kinetics", reason="needs a spectramr_io with a bolus")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 32
EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 40, "flip_deg": 60}
BOLUS = {"kind": "bolus", "images": 8, "start_s": 4.0, "scale_s": 1.0}
DELAYS = {"kind": "labelled_blood", "delays_s": [0.5, 2.0]}


def _scanner(agent, *, device="cpu", protocol=None, preset=None, **block):
    quiet = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    row: dict[str, Any] = {
        "item": "tracer", "matrix": N, "patients": ["brain/healthy"],
        "protocols": {"p": EPI | (protocol or {})}, "protocol_of": {"brain": ["p"]},
        "scanners": {"a": quiet | (preset or {})}, "tracer": {"agent": agent} | block,
    }  # fmt: skip
    scanner: Any = TwinScanner.for_item(
        ScannerTwinConfigSchema(**copy.deepcopy(row)), serves_kspace=False
    )
    scanner.device = torch.device(device)
    return scanner


def _item(scanner):
    return item_kind("tracer").build(
        scanner, protocol="p", patient_class="brain/healthy", preset="a", patient_seed=3,
        item_seed=5, coil_seed=1,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_a_bolus_darkens_the_brain_and_lets_it_recover(device):
    item = _item(_scanner(BOLUS, device=device))
    assert item["input"].shape == item["target"].shape == (8, N, N)
    assert item["contrast_kspace"].shape == (8, 4, N, N) and item["contrast_mask"].shape == (
        8,
        N,
        N,
    )
    flowing = item["cbf"][0] > 0
    course = item["target"][:, flowing].mean(1)
    assert float(course[0]) == pytest.approx(float(course[1]), rel=1e-3)
    # The third image is read 40 ms after the bolus came: the agent adds to the dephasing of the tissue.
    assert float(course[2]) == pytest.approx(float(course[0]), rel=1e-3)
    assert course.argmin() in (3, 4, 5)
    assert course.min() < 0.9 * course[0] and course[-1] > course.min()
    assert item["arterial_mmol_l"][0] == 0 < item["arterial_mmol_l"][4]
    assert torch.allclose(item["times_s"].diff(), item["times_s"].new_tensor(2.0))


@pytest.mark.parametrize("device", DEVICES)
def test_the_label_takes_signal_where_blood_has_arrived(device):
    item = _item(_scanner(DELAYS, device=device, protocol={"tr_ms": 4500, "flip_deg": 90}))
    images = item["target"]
    assert item["labelled"].tolist() == [0, 1, 0, 1]
    early, late = images[0] - images[1], images[2] - images[3]
    assert late[item["cbf"][0] > 0].mean() > 0
    assert (early - late).abs().amax() > 0


@pytest.mark.parametrize(("name", "full"), [("cbf", 100.0), ("cbv", 10.0), ("mtt_s", 10.0)])
def test_a_map_is_served_over_its_full_scale(name, full):
    item = _item(_scanner(BOLUS, target=name))
    assert item["target"].shape == (1, N, N)
    torch.testing.assert_close(item["target"] * full, item[name])
    assert 0 < item["target"].max() <= 1.5


def test_the_images_have_noise_and_lines_of_their_own():
    preset = {"acceleration": 4.0, "snr0": {"brain": 20.0}}
    shared = _item(_scanner(BOLUS, preset=preset))["contrast_mask"]
    apart = _item(_scanner(BOLUS, preset=preset, line_sampling="per_image"))
    assert (shared == shared[:1]).all()
    assert not (apart["contrast_mask"] == apart["contrast_mask"][:1]).all()
    before = apart["contrast_kspace"][:2]  # the same patient twice: the bolus has not come
    both = apart["contrast_mask"][:2].prod(0) > 0
    assert (before[0] - before[1])[:, both].abs().max() > 0


def test_provenance_names_it():
    scanner = _scanner(BOLUS, target="cbv")
    facts = optional_facts(scanner.config, scanner)["tracer"]
    assert facts["agent"]["images"] == 8 and facts["map_units"]["cbv"] == "ml / 100 g"
    json.dumps(facts)


def test_a_leakier_barrier_changes_the_images():
    agent = BOLUS | {"leakage": True}
    leaky = agent | {"permeability": {"white_matter": (0.3, 0.3, 0.05)}}
    tight, open_ = (_item(_scanner(a))["target"] for a in (agent, leaky))
    torch.testing.assert_close(tight[0], open_[0])  # before the bolus
    assert not torch.allclose(tight[-1], open_[-1], rtol=1e-3)
    with pytest.raises(ValueError, match="read with leakage"):
        _scanner(BOLUS | {"permeability": {"white_matter": (0.3, 0.3, 0.05)}})
