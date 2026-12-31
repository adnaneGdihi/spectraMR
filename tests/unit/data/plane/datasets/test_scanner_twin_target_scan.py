"""One simulated patient scanned at two fields: the low-field input and the high-field target."""

import pytest
import torch

pytest.importorskip("spectramr_io.tissue_micro", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {
    "patient_class": "brain/tumour", "preset": "a", "patient_seed": 7, "item_seed": 8,
    "coil_seed": 9,
}  # fmt: skip
SCAN = {"tr_ms": 2000, "te_ms": 100}


def _item(target_scan=None, high=SCAN, **scanner):
    protocols = {"low": SCAN} | ({"high": high} if target_scan else {})
    config = ScannerTwinConfigSchema(
        matrix=64, field_t=0.064, patients=["brain/tumour"], protocols=protocols,
        protocol_of={"brain": ["low"]}, target_scan=target_scan,
        scanners={"a": {"snr0": {"brain": 5.0}, "acceleration": 1.0, **scanner}},
    )  # fmt: skip
    return TwinScanner(config).build("low", **SEEDS)


def _pair(field_t=3.0, quantile=0.99, **scanner):
    row = {"field_t": field_t, "protocol_for": {"low": "high"}, "intensity_quantile": quantile}
    return _item(row, **scanner)


def test_the_input_is_the_scan_it_was_and_the_target_another_field():
    alone, pair, near = _item(), _pair(), _pair(field_t=0.3)
    torch.testing.assert_close(pair["input"] * pair["scale"], alone["input"] * alone["scale"])
    assert torch.equal(pair["input"], near["input"])
    assert torch.equal(pair["lesion_mask"], alone["lesion_mask"])
    assert not torch.allclose(pair["target"], near["target"], atol=1e-2)
    assert pair["target"].shape == alone["target"].shape


def test_each_side_is_scaled_by_its_own_quantile():
    pair = _pair(quantile=0.9)
    for key in ("input", "target"):
        assert float(torch.quantile(pair[key].flatten(), 0.9)) == pytest.approx(1.0, abs=1e-4)


def test_the_target_has_no_error_or_noise_of_the_input_scanner():
    plain, poor = _pair(), _pair(b0_hz_max=60.0, b1_range=(0.7, 1.3), snr0={"brain": 1.0})
    assert not torch.allclose(plain["input"], poor["input"], atol=1e-2)
    torch.testing.assert_close(plain["target"], poor["target"], atol=2e-3, rtol=0)


def test_the_target_lies_where_the_input_does():
    pair = _pair(snr0={"brain": 200.0}, snr0_field_t=0.064, head_offset_mm={"x": (25.0, 25.0)})
    # The head, not the noise floor around it: the middle of the columns above a tenth of the scale.
    middle = [
        float(torch.nonzero((pair[key][0] > 0.1).sum(0) > 4).float().mean())
        for key in ("input", "target")
    ]
    assert middle[0] == pytest.approx(middle[1], abs=1.5)
    assert abs(middle[1] - 31.5) > 3


def test_a_gradient_echo_target_beside_a_full_matrix_spin_echo_input():
    """Only the target needs coil maps here."""
    echo = {"family": "gradient_echo", "tr_ms": 20, "te_ms": 5, "flip_deg": 20}
    pair = _pair(high=echo)
    assert torch.isfinite(pair["target"]).all() and pair["target"].max() > 0
