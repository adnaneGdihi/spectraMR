"""eddy, concomitant_phase and iq_ghost run on spectramr_io: contract, determinism, folded draws.

Against the retired torch kernels the deterministic axis agreed to round-off (relative max 0) and the
stochastic ones in the 16-seed distribution of mean magnitude and severity (iq_ghost over 200 seeds,
z = 0.42), taken before the torch bodies were deleted.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.slice2d import kspace_phase
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

AXES = ("eddy", "concomitant_phase", "iq_ghost")
GEOM = AcquisitionGeometry(mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None)


def _x(shape=(2, 3, 32, 24)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


@pytest.mark.parametrize("axis", AXES)
def test_the_registry_resolves_the_tagged_kernel(axis):
    kernel = DEGRADATION_REGISTRY[axis].fn
    assert kernel.__module__ == kspace_phase.__name__
    assert native_axis_of(kernel) == axis


@pytest.mark.parametrize("axis", AXES)
def test_a_real_input_comes_back_complex(axis):
    out = apply_degradation(axis, _x().real.contiguous(), 0.6, seed=1)
    assert out.dtype == torch.complex64


@pytest.mark.parametrize("axis", AXES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.6, seed=0)


@pytest.mark.parametrize("axis", ["eddy", "iq_ghost"])
def test_a_stochastic_axis_is_seeded_and_moves_with_the_seed(axis):
    x = _x()
    a, b = apply_degradation(axis, x, 0.8, seed=1), apply_degradation(axis, x, 0.8, seed=1)
    assert torch.equal(a, b)
    assert not torch.equal(a, apply_degradation(axis, x, 0.8, seed=2))


@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_leaves_the_input_unchanged(axis):
    x = _x()
    torch.testing.assert_close(apply_degradation(axis, x, 0.0, seed=3), x, rtol=0, atol=1e-6)


def test_concomitant_phase_is_the_quadratic_phase_of_the_gradient():
    x, theta, b0, gmax, voxel, dur = _x(), 0.6, 0.3, 30.0, 2.0, 5.0
    h, w = x.shape[-2:]
    coef = 2 * math.pi * 42.577e6 * (theta * gmax * 1e-3) ** 2 * (dur * 1e-3) / (8 * b0)

    def axis(n):
        fov = n * voxel * 1e-3
        return torch.linspace(-fov / 2, fov / 2, n, dtype=torch.float64)

    r2 = axis(h).view(-1, 1) ** 2 + axis(w).view(1, -1) ** 2
    want = x * torch.exp(1j * coef * r2).to(torch.complex64)
    got = apply_degradation("concomitant_phase", x, theta, seed=0, voxel_size_mm=voxel)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_iq_ghost_draws_one_gain_pair_for_the_whole_batch():
    x = _x()
    full = apply_degradation("iq_ghost", x, 1.0, seed=5)
    torch.testing.assert_close(full[:1], apply_degradation("iq_ghost", x[:1], 1.0, seed=5))


def test_eddy_strength_replaces_the_theta_scaled_value():
    x = _x()
    a = apply_degradation("eddy", x, 0.2, seed=4, strength=2.0)
    b = apply_degradation("eddy", x, 0.9, seed=4, strength=2.0)
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="cannot be combined"):
        apply_degradation("eddy", x, 0.5, seed=4, strength=2.0, linear_phase_scale=3.0)


def test_eddy_names_its_options_so_a_misspelling_is_a_type_error():
    with pytest.raises(TypeError):
        apply_degradation("eddy", _x(), 0.5, seed=0, stength_x=1.0)


@pytest.mark.parametrize("axis", ["eddy", "iq_ghost"])
def test_the_slices_of_a_subject_share_one_draw_and_subjects_do_not(axis):
    base = _x((2, 1, 1, 32, 24))[:, :, 0]
    vol = base.unsqueeze(2).expand(2, 1, 3, 32, 24).contiguous()
    out = apply_degradation(axis, vol, 0.8, seed=2, geometry=GEOM)
    assert torch.equal(out[:, :, 0], out[:, :, 1]) and torch.equal(out[:, :, 0], out[:, :, 2])
    same = _x((1, 1, 32, 24)).expand(2, 1, 32, 24).contiguous()
    pair = apply_degradation(axis, same, 0.8, seed=2)
    if axis == "eddy":
        assert not torch.equal(pair[0], pair[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", AXES)
def test_cuda_runs_on_the_device_and_is_deterministic(axis):
    host = _x()
    x = host.cuda()
    out = apply_degradation(axis, x, 0.6, seed=3)
    assert out.device == x.device and out.shape == x.shape
    assert torch.equal(out, apply_degradation(axis, x, 0.6, seed=3))
    if axis == "concomitant_phase":
        torch.testing.assert_close(
            out.cpu(), apply_degradation(axis, host, 0.6, seed=3), rtol=1e-4, atol=1e-5
        )
