"""resolution_snr, recon_apodization and zero_fill_interp run on spectramr_io: contract and invariants.

Against the retired torch kernels the two deterministic axes agreed to a relative max of 2.4e-7 and
resolution_snr in the 16-seed distribution of mean magnitude and severity (200 seeds, z = -1.5), taken
before the torch bodies were deleted.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.catalogue import recon_kspace
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.slice2d import blur
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

MODULES = {
    "resolution_snr": blur,
    "recon_apodization": recon_kspace,
    "zero_fill_interp": recon_kspace,
}
GEOM = AcquisitionGeometry(mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None)


def _x(shape=(2, 3, 32, 24)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


@pytest.mark.parametrize("axis", MODULES)
def test_the_registry_resolves_the_tagged_kernel(axis):
    kernel = DEGRADATION_REGISTRY[axis].fn
    assert kernel.__module__ == MODULES[axis].__name__
    assert native_axis_of(kernel) == axis


@pytest.mark.parametrize("axis", MODULES)
def test_a_real_input_comes_back_complex_and_theta_zero_is_the_identity(axis):
    x = _x()
    out = apply_degradation(axis, x.real.contiguous(), 0.6, seed=1)
    assert out.dtype == torch.complex64
    torch.testing.assert_close(apply_degradation(axis, x, 0.0, seed=1), x, rtol=0, atol=0)


@pytest.mark.parametrize("axis", MODULES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.6, seed=0)


@pytest.mark.parametrize("window", ["hamming", "hann", "fermi"])
def test_recon_apodization_is_the_mixed_window_in_k_space(window):
    x, theta, strength = _x(), 0.7, 0.8
    w = recon_kspace.apodization_window(tuple(x.shape), (-2, -1), window, x.device, torch.float32)
    want = ifft2c(fft2c(x) * (1.0 - theta * strength * (1.0 - w)))
    got = apply_degradation(
        "recon_apodization", x, theta, seed=0, window=window, max_strength=strength
    )
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_recon_apodization_refuses_an_unknown_window_at_every_theta(theta):
    with pytest.raises(ValueError, match="window"):
        apply_degradation("recon_apodization", _x(), theta, seed=0, window="blackman")


@pytest.mark.parametrize("max_fraction", [0.3, 0.8])
def test_zero_fill_interp_keeps_the_central_box_of_k_space(max_fraction):
    x, theta = _x(), 0.9
    mask = recon_kspace.truncation_mask(
        tuple(x.shape), (-2, -1), 1.0 - theta * max_fraction, x.device
    )
    want = ifft2c(fft2c(x) * mask)
    got = apply_degradation("zero_fill_interp", x, theta, seed=0, max_fraction=max_fraction)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_zero_fill_interp_refuses_a_fraction_outside_the_unit_interval_at_every_theta(theta):
    with pytest.raises(ValueError, match="max_fraction"):
        apply_degradation("zero_fill_interp", _x(), theta, seed=0, max_fraction=1.0)


@pytest.mark.parametrize("axis", ["recon_apodization", "zero_fill_interp"])
def test_a_stack_is_its_slices_run_one_by_one(axis):
    vol = _x((1, 2, 3, 32, 24))
    got = apply_degradation(axis, vol, 0.6, seed=0, geometry=GEOM)
    for s in range(3):
        want = apply_degradation(axis, vol[:, :, s], 0.6, seed=0)
        torch.testing.assert_close(got[:, :, s], want, rtol=0, atol=1e-6)


def test_resolution_snr_is_seeded_and_moves_with_the_seed():
    x = _x()
    a, b = (
        apply_degradation("resolution_snr", x, 0.8, seed=1),
        apply_degradation("resolution_snr", x, 0.8, seed=1),
    )
    assert torch.equal(a, b)
    assert not torch.equal(a, apply_degradation("resolution_snr", x, 0.8, seed=2))


def test_resolution_snr_error_grows_with_theta_and_loses_high_frequencies():
    x = _x((4, 2, 32, 24))
    err = [
        float((apply_degradation("resolution_snr", x, t, seed=3) - x).norm() / x.norm())
        for t in (0.2, 0.6, 1.0)
    ]
    assert err == sorted(err) and err[0] > 0.0
    hi = lambda v: float(fft2c(v)[..., :4, :].abs().mean())  # noqa: E731  # outer ky rows
    out = apply_degradation("resolution_snr", x, 1.0, seed=3, snr_floor_db=200.0)
    assert hi(out) < 0.5 * hi(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", MODULES)
def test_cuda_runs_on_the_device_and_is_deterministic(axis):
    host = _x()
    x = host.cuda()
    out = apply_degradation(axis, x, 0.6, seed=3)
    assert out.device == x.device and out.shape == x.shape
    assert torch.equal(out, apply_degradation(axis, x, 0.6, seed=3))
    if axis != "resolution_snr":
        torch.testing.assert_close(
            out.cpu(), apply_degradation(axis, host, 0.6, seed=3), rtol=1e-4, atol=1e-5
        )
