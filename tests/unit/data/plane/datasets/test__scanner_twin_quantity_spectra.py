"""The served item of ``scan.kind: spectra``: channels of an image, or of the pixel of a voxel. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.deuterium", reason="needs a spectramr_io with these scans")

from tests.unit.data.plane.datasets._quantity_items import DEVICES, quantity_of, quantity_scanner


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("name", "scans"), [("press", 1), ("mega_press", 2), ("phosphorus", 1), ("deuterium", 1)]
)
def test_the_keys_of_an_item(name, scans, device):
    scanner = quantity_scanner(name, device=device)
    scan, n = scanner.config.quantity.scan, scanner.config.matrix
    item = quantity_of(scanner)
    side = 1 if scan.voxel else n
    points = item["spectrum_ppm"].numel()
    assert item["input"].shape == (2 * scans * points, side, side)
    shape = (len(scan.metabolites), side, side)
    assert item["target"].shape == item["input_estimate"].shape == shape
    for key in ("map_mask", "lesion_mask", "b0_hz"):
        assert item[key].shape == (1, side, side), key
    assert ("voxel_mask" in item) == (scan.voxel is not None)
    assert "contrast_kspace" not in item and "sensitivity_complex" not in item
    for key, value in item.items():
        if isinstance(value, torch.Tensor) and key != "slice_index":
            assert value.device.type == device and torch.isfinite(value).all(), key
    assert item["target"].any()


def test_the_window_of_ppm_cuts_the_points_and_keeps_their_values():
    cut, whole = (
        quantity_of(quantity_scanner("press", scan={"ppm": p})) for p in ([1.8, 3.6], None)
    )
    points = whole["spectrum_ppm"]
    kept = (points >= 1.8) & (points < 3.6)
    torch.testing.assert_close(cut["spectrum_ppm"], points[kept])
    real = (whole["input"][: points.numel()] * whole["scale"])[kept]
    torch.testing.assert_close(cut["input"][: int(kept.sum())] * cut["scale"], real)


def test_the_noise_of_the_preset_is_in_the_spectra_and_stated():
    quiet = quantity_of(quantity_scanner("press"))
    item = quantity_of(quantity_scanner("press", scanner={"snr0": {"brain": 1000.0}}))
    assert item["spectrum_noise_std"] > quiet["spectrum_noise_std"]
    assert torch.equal(item["target"], quiet["target"])
    added = item["input"] * item["scale"] - quiet["input"] * quiet["scale"]
    assert added.std() > 0


def test_the_voxel_is_drawn_for_the_patient_and_lies_inside_the_image():
    scanner = quantity_scanner("deuterium")
    masks = [quantity_of(scanner, seed=s)["voxel_mask"] for s in (3, 3, 4)]
    assert torch.equal(masks[0], masks[1]) and not torch.equal(masks[0], masks[2])
    assert all(m.any() for m in masks)
