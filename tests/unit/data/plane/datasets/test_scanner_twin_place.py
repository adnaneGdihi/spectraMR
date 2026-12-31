"""The place of the head in a scan of ``item: scan``. SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

N = 128
FOV = 256.0  # 2 mm a pixel


def _item(head: Any = None, axis: int = -1, seed: int = 5, device: str = "cpu") -> dict:
    config = {
        "matrix": N, "patients": ["brain/tumour"], "field_t": 0.3, "phase_encode_axis": axis,
        "fov_mm": {"brain": FOV}, "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}},
        "protocol_of": {"brain": ["t1w"]}, "n_coils": 2,
        "scanners": {"a": {"snr0": {"brain": 6.0}, "snr0_field_t": 0.3, "acceleration": 2.0,
                           "head_offset_mm": head}},
    }  # fmt: skip
    twin = TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=False)
    twin.device = torch.device(device)
    return twin.build(
        "t1w", preset="a", patient_class="brain/tumour", patient_seed=3, item_seed=seed, coil_seed=1
    )


def _centre(image: torch.Tensor) -> list[float]:
    head = image.abs()[0] > 0.15 * image.abs().max()
    return head.nonzero().float().mean(0).tolist()


@pytest.mark.parametrize("axis", [-2, -1])
def test_head_and_lesion_move_together_and_the_coils_stay(axis):
    plain, moved = (_item(h, axis) for h in (None, {"y": [12, 12], "x": [-8, -8]}))
    before, after = (_centre(i["target"]) for i in (plain, moved))
    assert after[0] - before[0] == pytest.approx(6, abs=0.3)
    assert after[1] - before[1] == pytest.approx(-4, abs=0.3)
    assert torch.equal(moved["lesion_mask"], plain["lesion_mask"].roll((6, -4), (-2, -1)))
    assert torch.equal(moved["mask"], plain["mask"])
    torch.testing.assert_close(
        moved["sensitivity_complex"], plain["sensitivity_complex"], atol=1e-5, rtol=0
    )


def test_the_place_is_drawn_per_scan_and_repeats_for_its_seed():
    ranges = {"y": [-10, 30]}
    rows = [_centre(_item(ranges, seed=s)["target"])[0] for s in range(6)]
    plain = _centre(_item()["target"])
    assert max(rows) - min(rows) > 3
    assert all(-5.5 < r - plain[0] < 15.5 for r in rows)
    assert _centre(_item(ranges, seed=0)["target"])[0] == rows[0]
    assert _centre(_item(ranges)["target"])[1] == pytest.approx(plain[1], abs=0.3)


def test_no_offset_is_bit_identical_to_the_centred_head():
    plain, zero = _item(), _item({"y": [0, 0]})
    for name in ("input", "target", "lesion_mask", "sensitivity_complex", "measured_kspace"):
        assert torch.equal(plain[name], zero[name])


@pytest.mark.parametrize("ranges", [{"y": [110, 110]}, {"x": [-110, -110]}])
def test_a_head_that_would_leave_the_image_is_refused(ranges):
    with pytest.raises(ValueError, match="out of fov_mm"):
        _item(ranges)
