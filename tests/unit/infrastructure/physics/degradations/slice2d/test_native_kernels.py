"""The registry axes whose only kernel is spectramr_io: reached by every mode, correct, refusing.

The deterministic axes are checked against their closed-form k-space definitions; the retired
torch kernels agreed with the native ones to 7.2e-7 relative (float32) and the stochastic ones in
16-seed moments to 3.1 % before deletion.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation, native_call
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.slice2d import native_kernels
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError
from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c

NATIVE_AXES = (
    "nyquist_ghost",
    "t2star_blur",
    "slice_pve",
    "stimulated_echo",
    "radial_undersamp",
    "chemical_shift",
)


def _x(shape=(2, 3, 32, 24)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


def _readout_window(x: torch.Tensor, weight) -> torch.Tensor:
    k = fft2c(x)
    return ifft2c(k * weight(centred_freqs(k.shape[-1], k.device).view(1, 1, 1, -1)))


@pytest.mark.parametrize("axis", NATIVE_AXES)
def test_the_registry_resolves_the_native_kernel(axis):
    impl = DEGRADATION_REGISTRY[axis].implementations[AcquisitionMode.SLICE_2D]
    assert impl.kernel.__module__ == native_kernels.__name__


@pytest.mark.parametrize("axis", NATIVE_AXES)
@pytest.mark.parametrize("mode", list(AcquisitionMode))
def test_every_mode_calls_the_native_seam(axis, mode, monkeypatch):
    if mode not in DEGRADATION_REGISTRY[axis].implementations:
        pytest.skip(f"{axis} declares no {mode.value} mode")
    seen = []
    real = native_call.degrade_axis
    monkeypatch.setattr(
        native_call,
        "degrade_axis",
        lambda source, name, x, *a, **k: (
            seen.append((name, x.dim())) or real(source, name, x, *a, **k)
        ),
    )
    if mode is AcquisitionMode.SLICE_2D:
        out = apply_degradation(axis, _x(), 0.6, seed=3)
        assert out.shape == (2, 3, 32, 24)
    else:
        v = _x((1, 2, 4, 32, 24))
        out = apply_degradation(
            axis, v, 0.6, seed=3, geometry=AcquisitionGeometry(mode=mode, voxel_mm=None)
        )
        assert out.shape == v.shape
    assert seen == [(axis, 4)]


def test_nyquist_ghost_is_the_odd_line_phase():
    x = _x()
    phase = torch.zeros(32)
    phase[1::2] = 0.6 * math.pi
    want = ifft2c(fft2c(x) * torch.exp(1j * phase).view(1, 1, -1, 1))
    torch.testing.assert_close(
        apply_degradation("nyquist_ghost", x, 0.6, seed=0), want, atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("echo", ["spin", "gradient"])
def test_t2star_blur_is_the_readout_decay(echo):
    x, r = _x(), 0.6 * 4.0
    want = _readout_window(x, lambda f: torch.exp(-r * (f.abs() if echo == "spin" else f)))
    got = apply_degradation("t2star_blur", x, 0.6, seed=0, echo=echo)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


def test_slice_pve_is_the_readout_gaussian():
    x, sigma = _x(), 0.6 * 20 / 4.0
    want = _readout_window(x, lambda f: torch.exp(-2.0 * math.pi**2 * sigma**2 * f**2))
    torch.testing.assert_close(
        apply_degradation("slice_pve", x, 0.6, seed=0), want, atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("axis", ["t2star_blur", "slice_pve"])
def test_theta_zero_returns_a_real_input_unchanged(axis):
    x = _x().abs()
    assert apply_degradation(axis, x, 0.0, seed=0) is x


@pytest.mark.parametrize("axis", ["stimulated_echo", "radial_undersamp"])
def test_a_stochastic_axis_is_seeded_and_moves_with_the_seed(axis):
    x = _x()
    a, b = apply_degradation(axis, x, 0.8, seed=1), apply_degradation(axis, x, 0.8, seed=1)
    assert torch.equal(a, b)
    assert not torch.equal(a, apply_degradation(axis, x, 0.8, seed=2))


@pytest.mark.parametrize("axis", NATIVE_AXES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.6, seed=0)


def test_chemical_shift_fat_map_reaches_the_seam_as_an_input_in_every_fold():
    x, fat = (
        _x((1, 2, 3, 32, 24)),
        torch.rand(1, 1, 3, 32, 24, generator=torch.Generator().manual_seed(1)),
    )
    geometry = AcquisitionGeometry(mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None)
    got = apply_degradation(
        "chemical_shift", x, 0.5, seed=1, geometry=geometry, fat_fraction_map=fat
    )
    folded = apply_degradation(
        "chemical_shift", x.reshape(1, 6, 32, 24), 0.5, seed=1,
        fat_fraction_map=fat.expand(1, 2, 3, 32, 24).reshape(1, 6, 32, 24),
    )  # fmt: skip
    torch.testing.assert_close(got, folded.reshape(1, 2, 3, 32, 24), atol=0, rtol=0)
    assert not torch.equal(
        got, apply_degradation("chemical_shift", x, 0.5, seed=1, geometry=geometry)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", NATIVE_AXES)
def test_cuda_runs_on_the_device_without_a_host_sync(axis):
    host = _x()
    x = host.cuda()
    reference = apply_degradation(axis, host, 0.6, seed=3)
    apply_degradation(axis, x, 0.6, seed=3)  # warm-up: plan + NVRTC
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = apply_degradation(axis, x, 0.6, seed=3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert out.device == x.device and out.shape == x.shape
    if axis in ("nyquist_ghost", "t2star_blur", "slice_pve", "chemical_shift"):
        torch.testing.assert_close(out.cpu(), reference, rtol=1e-4, atol=1e-5)
