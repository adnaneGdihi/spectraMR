"""A flow read from a file in a served slab and a served slice. All data is SIMULATED."""

import copy
import json
import math
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.flow_import", reason="needs a spectramr_io that imports flows")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_flow_field as module
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SPEEDS = (60.0, 20.0)
RADIUS = 10.0


@pytest.fixture
def tube(tmp_path):
    """Poiseuille's flow along +z with ``SPEEDS`` on the axis in the two halves of a beat."""
    axes = [np.arange(-h, h + 1.0, 2.0) for h in (30.0, 14.0, 14.0)]
    _, y, x = np.meshgrid(*axes, indexing="ij")
    gain = np.clip(1 - (x**2 + y**2) / RADIUS**2, 0, None)
    unit = np.stack([0 * gain, 0 * gain, gain])
    arrays = {
        "velocity_cm_s": np.asarray(SPEEDS)[:, None, None, None, None] * unit,
        "spacing_mm": np.full(3, 2.0), "first_mm": np.array([-14.0, -14.0, -30.0]),
        "lumen": (x**2 + y**2 <= RADIUS**2).astype(np.uint8),
    }  # fmt: skip
    path = tmp_path / "tube.npz"
    np.savez(path, **arrays)
    module._given.cache_clear()
    return path, arrays


def _config(path, *, protocol=None, field=None, **block):
    row: dict[str, Any] = {
        "matrix": 48, "fov_mm": {"abdomen": 192.0}, "n_coils": 2, "item": "phase_contrast",
        "patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["pc"]},
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4.0, "flip_deg": 15} | (protocol or {})},
        "scanners": {"a": {"snr0": {"abdomen": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}},
        "phase_contrast": {
            "heart_phases": 2, "flow_field": {"file": str(path), "shift_mm": [0, -20, 0]} | (field or {})
        } | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


SLAB = {"volume": {"partitions": 8, "slice_mm": 4.0}}


def _item(config, *, device="cpu", patient=3):
    scanner: Any = TwinScanner.for_item(config, serves_kspace=True)
    scanner.encoding = VelocityEncoding(1.5, "four_point_reference", ("x", "y", "z"))
    scanner.device = torch.device(device)
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class="abdomen/healthy", preset="a", patient_seed=patient,
        item_seed=5, coil_seed=1,
    )  # fmt: skip


#: mL/s of the tube at a speed of 1 cm/s on its axis.
UNIT_FLOW = math.pi * (RADIUS / 10) ** 2 / 2


@pytest.mark.parametrize("device", DEVICES)
def test_a_slab_carries_the_flow_of_the_file(tube, device):
    item = _item(_config(tube[0], **SLAB), device=device)
    assert item["metadata"]["flow_vessel"] == "flow_field"
    want = torch.tensor(SPEEDS) * UNIT_FLOW
    got = item["volume_flow_ml_s"].cpu()
    # The middles of the two halves of the beat are the two frames of the file.
    torch.testing.assert_close(got, want[:, None].expand_as(got), rtol=0.08, atol=0.0)
    moving = item["velocity"][2].abs() > 0
    assert moving.any() and bool((item["velocity"][:2].abs() < 1e-6).all())
    assert "inlet_mask" in item and "outlet_mask" not in item
    # The phase of the images tells it too.
    phase = (item["target"][3] * item["target"][0].conj()).angle() / math.pi * item["venc"][2]
    core = item["velocity"][2] > 0.4
    assert float((phase[core] - item["velocity"][2][core]).abs().mean()) < 0.08
    told = json.loads(item["metadata"]["flow_field"])
    assert told["beat_ms"] == 900.0 and told["divergence"]["given"]["relative"] < 1e-6


def test_a_slice_carries_the_flow_of_the_file(tube):
    item = _item(_config(tube[0], protocol={"te_ms": 7.0, "tr_ms": 12}))
    flow = (item["inlet_mask"][None] * item["velocity"].movedim(1, 0)).sum(
        (1, 2, 3)
    )  # mm^2 m/s: mL/s
    assert float(flow[0] / flow[1]) == pytest.approx(SPEEDS[0] / SPEEDS[1], rel=0.05)
    assert float(flow[0]) == pytest.approx(SPEEDS[0] * UNIT_FLOW, rel=0.15)


def test_a_turn_sends_the_blood_the_other_way(tube):
    turned = {"rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
    up, down = (_item(_config(tube[0], field=f, **SLAB)) for f in ({}, turned))
    torch.testing.assert_close(
        up["volume_flow_ml_s"], -down["volume_flow_ml_s"], rtol=0.02, atol=0.1
    )


def test_lines_are_left_out_of_the_input_alone(tube):
    config = _config(tube[0], line_sampling="per_phase", **SLAB)
    fast = config.model_copy(
        update={"scanners": {"a": config.scanners["a"].model_copy(update={"acceleration": 2.0})}}
    )
    item, full = _item(fast), _item(config)
    read = item["mask"].mean()
    assert 0.3 < read < 0.7
    assert not torch.equal(item["mask"][:, 0], item["mask"][:, 1])
    torch.testing.assert_close(item["velocity"], full["velocity"])


def test_the_file_is_checked_and_named(tube, tmp_path):
    path, arrays = tube
    with pytest.raises(FileNotFoundError, match="there is no file"):
        _item(_config(tmp_path / "none.npz", **SLAB))
    np.savez(tmp_path / "less.npz", velocity_cm_s=arrays["velocity_cm_s"])
    with pytest.raises(ValueError, match="has no spacing_mm, first_mm"):
        _item(_config(tmp_path / "less.npz", **SLAB))
    np.savez(tmp_path / "flat.npz", **arrays | {"velocity_cm_s": np.zeros((3, 4))})
    with pytest.raises(ValueError, match=r"flat\.npz: FlowField: velocity_cm_s must be"):
        _item(_config(tmp_path / "flat.npz", **SLAB))
    with pytest.raises(ValueError, match="needs heart_phases above 1"):
        _item(_config(path, heart_phases=1, **SLAB))
    with pytest.raises(ValueError, match="meets no cell of the layers"):
        _item(_config(path, field={"shift_mm": [0, 0, 900]}, **SLAB))


def test_the_record_holds_the_file(tube):
    from spectramr.core.dispatch_snapshot import sha256_file

    told = module.field_record(_config(tube[0], **SLAB))["flow_field"]
    assert told["sha256"] == sha256_file(tube[0]) and told["peak_cm_s"] == SPEEDS[0]
    assert told["shape"] == [2, 3, 31, 15, 15] and told["divergence"]["relative"] < 1e-6
    assert module.field_record(_config(tube[0]).model_copy(update={"phase_contrast": None})) == {}
