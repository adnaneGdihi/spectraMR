"""``item: saturation`` as coil k-space (``data.domain.output: kspace``). SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.strategies.mixins.validation_context import fold_depth

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N, IMAGES, COILS = 32, 3, 4


def _item(kspace, device="cpu", coils=None):
    preset = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "center_fraction": 0.125}
    config = ScannerTwinConfigSchema(
        item="saturation", matrix=N, fov_mm={"brain": 224.0}, patients=["brain/tumour"],
        protocols={"p": {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90,
                         "dwell_us": 4.0}},
        protocol_of={"brain": ["p"]}, n_coils=COILS,
        scanners={"a": preset | ({"coils": coils} if coils else {})},
        saturation={"scan": {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]}, "solutes": ["amide"],
                    "train": {"b1_ut": 1.5, "pulse_ms": 500.0}, "target": "series",
                    "line_sampling": "per_image"},
        corrects=["noise", "undersampling"],
    )  # fmt: skip
    scanner: Any = TwinScanner.for_item(config, serves_kspace=kspace)
    scanner.device = torch.device(device)
    return scanner.build(
        "p", preset="a", patient_class="brain/tumour", patient_seed=3, item_seed=5, coil_seed=1
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("coils", [None, {"kind": "dielectric"}])
def test_each_image_is_one_slice_of_a_volume(device, coils):
    """The layout ``physics_driven`` folds into its batch: ``[B, C, H, W, I]`` to ``[B I, C, H, W]``."""
    item, images = _item(True, device, coils), _item(False, device, coils)
    assert item["input"].shape == item["target"].shape == (COILS, N, N, IMAGES)
    assert item["mask"].shape == item["lesion_mask"].shape == (1, N, N, IMAGES)
    assert item["input"].is_complex() and item["input"].device.type == device
    assert "contrast_kspace" not in item and torch.equal(item["scale"], images["scale"])

    def folded(key):
        return fold_depth(as_complex_coils(item[key][None], name=key))[0]

    kspace, target, maps = folded("input"), folded("target"), folded("sensitivity_complex")
    mask = fold_depth(item["mask"][None])[0]
    assert torch.equal(kspace, images["contrast_kspace"])
    assert torch.equal(mask[:, 0], images["contrast_mask"]) and not torch.equal(mask[0], mask[1])
    assert not (kspace * (1 - mask)).any()
    for k, wanted in ((kspace, "input"), (target, "target")):
        combined = (maps.conj() * ifft2c(k)).sum(1).abs()
        assert torch.allclose(combined, images[wanted], atol=1e-6)
    # Where a line was read, the target is the measurement without its noise.
    read = mask.expand_as(kspace) > 0
    error = (kspace - target)[read].abs().square().mean().sqrt()
    assert 0 < error < 0.3 * target[read].abs().square().mean().sqrt()
