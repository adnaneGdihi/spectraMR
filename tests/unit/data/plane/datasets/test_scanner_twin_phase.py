"""``coils.map_phase: first_coil``: coil maps on the phase convention of maps estimated from a scan.
SIMULATED."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c

N = 64


def _item(map_phase: str, item_seed: int = 5, axis: int = -2) -> dict[str, Any]:
    config = {
        "matrix": N, "patients": ["brain/healthy"], "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}},
        "protocol_of": {"brain": ["t1w"]}, "phase_encode_axis": axis,
        "scanners": {"a": {"snr0": {"brain": 60.0}, "acceleration": 2.0,
                           "coils": {"map_phase": map_phase}}},
    }  # fmt: skip
    twin = TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=True)
    return twin.build(
        "t1w", preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=item_seed,
        coil_seed=1,
    )  # fmt: skip


def _image(item: dict[str, Any], key: str = "target") -> torch.Tensor:
    return (item["sensitivity_complex"].conj() * ifft2c(item[key])).sum(0)


@pytest.mark.parametrize("axis", [-2, -1])
def test_the_image_keeps_the_phase_of_the_first_coil_and_its_magnitude(axis):
    exact, estimated = (_item(p, axis=axis) for p in ("exact", "first_coil"))
    a, b = _image(exact), _image(estimated)
    assert a.imag.norm() < 0.05 * a.norm()
    assert b.imag.norm() > 0.1 * b.norm() < 10 * b.real.norm()
    torch.testing.assert_close(a.abs(), b.abs(), atol=1e-4, rtol=0)
    maps = estimated["sensitivity_complex"]
    assert maps[0].imag.abs().max() < 1e-6 and maps[0].real.min() >= 0
    first = exact["sensitivity_complex"][0]
    left = b * (first / first.abs()).conj()  # the receiver's constant is all that remains
    head = b.abs() > 0.2
    turn = left[head] / left[head].abs()
    assert (turn - turn.mean()).abs().square().mean().sqrt() < 0.05
    # Input and target of a scan share it, so data consistency still holds.
    kept = estimated["mask"].bool().expand_as(maps)
    gap = (estimated["measured_kspace"] - estimated["target"])[kept].norm()
    assert gap < 0.1 * estimated["target"][kept].norm()


def test_the_constant_changes_from_scan_to_scan_and_not_from_run_to_run():
    a, again, b = (_image(_item("first_coil", s)) for s in (5, 5, 6))
    assert torch.equal(a, again)
    turn = (b * a.conj()).sum()
    assert abs(float(turn.angle())) > 0.05


def test_maps_estimated_from_the_scan_have_this_phase():
    """ESPIRiT of the simulated calibration lines, as the maps of the M4Raw arms are made."""
    from spectramr_io.csm_espirit import espirit_maps

    item = _item("first_coil")
    found = espirit_maps(item["target"][None], acs_size=24)[0]
    head = _image(item).abs() > 0.2
    agree = found[:, head] * item["sensitivity_complex"][:, head].conj()
    agree = agree.sum(0) / agree.abs().sum(0)
    assert agree.real.median() > 0.98
