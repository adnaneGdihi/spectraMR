"""``data.scanner_twin.phase_contrast.csf``: the CSF of a served item against the stroke volumes that the
library was asked for. All data is SIMULATED."""

import copy
import json
import math
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.csf_slab", reason="needs a spectramr_io whose CSF moves")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_csf as csf
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding

N, T, FOV = 32, 8, 224.0
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
#: The closed form of a slab needs the steady state.
STEADY = {
    "pc": {"family": "phase_contrast", "tr_ms": 40, "te_ms": 16, "flip_deg": 15, "dummies": 400}
}
SLAB = {"partitions": 8, "slice_mm": 4.0}
#: Every number stated, so that a truth can be computed from them.
CSF = {"subarachnoid_ul": [600, 600], "aqueduct_ul": [43, 43], "lags_deg": [5, 5]}


def _config(block, **over):
    row: dict[str, Any] = {
        "item": "phase_contrast", "matrix": N, "fov_mm": {"brain": FOV}, "n_coils": 2,
        "patients": ["brain/healthy"],
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 40, "te_ms": 16, "flip_deg": 15}},
        "protocol_of": {"brain": ["pc"]},
        "scanners": {"a": {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}},
        "phase_contrast": {"heart_phases": T} | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


def _item(block, *, device="cpu", patient=3, venc=0.02, **over):
    scanner: Any = TwinScanner.for_item(_config(block, **over), serves_kspace=True)
    scanner.device, scanner.encoding = (
        torch.device(device),
        VelocityEncoding(venc, "two_point", ("z",)),
    )
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class="brain/healthy", preset="a", patient_seed=patient,
        item_seed=5, coil_seed=1,
    )  # fmt: skip


def _half_beat_ul(flow_ml_s):
    """The volume that passes in half a beat of 870 ms, from the mean of the absolute flow."""
    return float(flow_ml_s.abs().mean()) * 0.870 / 2 * 1e3


def test_the_csf_of_a_slice_joins_its_blood():
    still, item = _item({}), _item({"csf": CSF})
    # The blood keeps its speed where no CSF is.
    blood = still["vessel_mask"] > 0
    assert item["vessel_mask"].sum() > 3 * still["vessel_mask"].sum()
    torch.testing.assert_close(
        item["velocity"][:, 0][..., blood], still["velocity"][:, 0][..., blood], atol=0.02, rtol=0.1
    )
    assert item["metadata"]["flow_vessel"] == "subarachnoid"
    flow = (item["velocity"][0] * item["inlet_mask"][0]).sum((-1, -2))
    # Nothing is gained over a beat, and the stroke volume is that of the height: 0 at the top.
    assert abs(float(flow.mean())) < 0.05 * float(flow.abs().max())
    expected = 600 * (1 - 75 / 135)
    assert 0.6 * expected < _half_beat_ul(flow) < 1.4 * expected


def test_the_flow_of_a_slab_has_the_stroke_volume_of_every_height():
    config = _config({"csf": CSF, "volume": SLAB}, protocols=STEADY)
    scanner: Any = TwinScanner.for_item(config, serves_kspace=True)
    scanner.device = torch.device("cpu")
    layers = scanner.layers("brain/healthy", 3, "a")
    flow = csf.csf_flow(config.phase_contrast, layers, 3)
    told = [n["stroke_ul"] for n in flow.record["csf"] if n["part"] == "subarachnoid"]
    cell_cm2 = (FOV / N / 2) ** 2 * 1e-2
    index = list(flow.record["vessels"]).index("subarachnoid")
    through = torch.stack([flow.through_cm_s(t)[index] for t in range(T)]) * cell_cm2
    # Eight samples of a cosine: its mean is within 6 % of 2 / pi.
    strokes = [_half_beat_ul(through[:, k]) for k in range(SLAB["partitions"])]
    assert strokes == pytest.approx(told, rel=0.06) and strokes == sorted(strokes, reverse=True)


def test_a_slab_serves_the_volume_flow_of_every_partition():
    item = _item({"csf": CSF, "volume": SLAB}, protocols=STEADY)
    assert item["volume_flow_ml_s"].shape == (T, SLAB["partitions"])
    assert "outlet_mask" not in item and "blood" not in item["metadata"]
    assert item["metadata"]["flow_vessel"] == "subarachnoid"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "block",
    [
        pytest.param({"csf": CSF | {"slice_z_mm": -20.0}}, id="slice"),
        pytest.param({"csf": CSF, "volume": SLAB}, id="slab"),
    ],
)
def test_the_reference_decodes_to_the_csf_that_moves(block, device):
    item = _item(block, device=device, **({"protocols": STEADY} if "volume" in block else {}))
    turn = (item["target"][1] * item["target"][0].conj()).angle() * item["venc"][0] / math.pi
    fluid = (item["vessel_mask"] > 0).expand_as(turn)
    truth = item["velocity"][0]
    # Tissue at rest shares the voxels of the narrow spaces.
    assert (turn - truth)[fluid].norm() < 0.6 * truth[fluid].norm() < (turn + truth)[fluid].norm()


def test_the_aqueduct_is_drawn_and_measured_in_a_slice_that_cuts_it():
    block = {"csf": CSF | {"slice_z_mm": -20.0, "aqueduct_mm": [4.0, 4.0]}}
    fine = {"matrix": 64, "fov_mm": {"brain": FOV}}
    item = _item(block, **fine)
    plane = item["inlet_mask"][0]
    assert item["metadata"]["flow_vessel"] == "aqueduct"
    assert float(plane.sum()) == pytest.approx(math.pi * 4, rel=0.15)
    assert _half_beat_ul((item["velocity"][0] * plane).sum((-1, -2))) == pytest.approx(43, rel=0.4)
    # Without the drawn arteries of the reference slice.
    assert json.loads(item["metadata"]["csf"])["aqueduct_mm"] == 4.0


def test_the_fourth_ventricle_and_breathing_change_the_flow():
    block = {"slice_z_mm": -45.0, "breath": {"phase": [0.25, 0.25]}}
    item = _item({"csf": CSF | block | {"fourth_ventricle": True}})
    plain = _item({"csf": CSF | {"slice_z_mm": -45.0}})
    assert not torch.equal(item["target"], plain["target"])
    moved = (item["velocity"][0] * plain["inlet_mask"][0]).sum((-1, -2)).mean()
    rest = (plain["velocity"][0] * plain["inlet_mask"][0]).sum((-1, -2)).mean()
    assert moved > rest + 0.1  # inspiration lifts the CSF


def test_a_patient_draws_the_same_csf_everywhere():
    block = {"csf": {"aqueduct_ul": [20, 60], "breath": {}}}
    config = _config(block)
    [one, again, other] = [csf.csf_record(config, seed)["csf"] for seed in (3, 3, 4)]
    assert one == again != other
    assert 20 <= one["aqueduct_ul"] <= 60 and one["subarachnoid_ul"] == 615.0
    more = _config({"csf": block["csf"] | {"net_ml_min": [-0.5, -0.4]}})
    assert csf.csf_record(more, 3)["csf"]["aqueduct_ul"] == one["aqueduct_ul"]
    assert csf.csf_record(_config({}), 3) == {} == csf.csf_entry(_config({}), 3)
