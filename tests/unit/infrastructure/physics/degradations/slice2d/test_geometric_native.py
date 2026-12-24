"""The five geometric and warp axes run on spectramr_io: contract, determinism, folded draws.

All five draw. Against the retired torch kernels the theta-independent nulls agreed to round-off and
the warps in distribution (400 seeds, |z| < 2.4; geometric_warp over 4000 seeds, |z| < 1.1), taken
before the torch bodies were deleted. mechanical_vibration's sideband magnitudes agreed to 1e-6 and its
draws in distribution (10000 seeds, |z| < 1.5).
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degrade_seam import (
    UnsupportedDegradationError,
    degrade_provenance,
)

from ..catalogue.invariants import phantom

AXES = (
    "geometric_warp",
    "gradient_nonlinearity",
    "gradient_scaling_drift",
    "gradwarp_residual",
    "mechanical_vibration",
)


@pytest.mark.parametrize("axis", AXES)
def test_the_registry_resolves_the_tagged_kernel_and_the_seam_fires(axis):
    kernel = DEGRADATION_REGISTRY[axis].fn
    assert native_axis_of(kernel) == axis
    apply_degradation(axis, phantom(None), 0.6, seed=12)
    record = degrade_provenance()[f"physics_registry/{axis}"]
    assert record["master_seed"] == 12 and record["backend"] == "cpu"


@pytest.mark.parametrize("axis", AXES)
def test_a_real_input_comes_back_complex(axis):
    out = apply_degradation(axis, phantom(None).real.contiguous(), 0.6, seed=1)
    assert out.dtype == torch.complex64


@pytest.mark.parametrize("axis", AXES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, phantom(None).requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, phantom(None).to(torch.complex128), 0.6, seed=0)


@pytest.mark.parametrize("axis", AXES)
def test_the_draw_is_seeded_and_moves_with_the_seed(axis):
    x = phantom(None, batch=2)
    a = apply_degradation(axis, x, 0.8, seed=1)
    assert torch.equal(a, apply_degradation(axis, x, 0.8, seed=1))
    assert not all(torch.equal(a, apply_degradation(axis, x, 0.8, seed=s)) for s in (2, 3, 4))


@pytest.mark.parametrize("axis", AXES)
def test_a_misspelt_option_is_refused(axis):
    with pytest.raises((TypeError, ValueError), match="bogus_option"):
        apply_degradation(axis, phantom(None), 0.5, seed=0, bogus_option=1.0)


def test_gradient_nonlinearity_severity_replaces_the_theta_scaled_value():
    x, name = phantom(None), "gradient_nonlinearity"
    a = apply_degradation(name, x, 0.2, seed=4, severity=5e-5)
    assert torch.equal(a, apply_degradation(name, x, 0.9, seed=4, severity=5e-5))
    with pytest.raises(ValueError, match="cannot be combined"):
        apply_degradation(name, x, 0.5, seed=4, severity=5e-5, max_severity=1e-4)


@pytest.mark.parametrize("axis", AXES)
def test_folded_slices_of_a_subject_share_one_draw(axis):
    geometry = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
    x = phantom(None)
    pair = x.expand(2, -1, -1, -1).contiguous()
    # A one-channel fold of the same slice twice must come back twice the same.
    out = apply_degradation(axis, torch.cat([x, x], dim=1), 0.8, seed=2, geometry=geometry)
    torch.testing.assert_close(out[:, :2], out[:, 2:])
    assert apply_degradation(axis, pair, 0.8, seed=2).shape == pair.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", AXES)
def test_cuda_matches_the_host_and_is_deterministic(axis):
    host = phantom(None, batch=2)
    x = host.cuda()
    out = apply_degradation(axis, x, 0.6, seed=3)
    assert out.device == x.device and out.shape == x.shape
    assert torch.equal(out, apply_degradation(axis, x, 0.6, seed=3))
    torch.testing.assert_close(
        out.cpu(), apply_degradation(axis, host, 0.6, seed=3), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(("axis", "other"), [("pe", "ro"), ("ro", "pe")])
def test_vibration_axis_option_reaches_the_kernel(axis, other):
    name = "mechanical_vibration"
    # A line along the readout does not change under readout motion, and likewise for phase encode.
    x = torch.zeros(1, 1, 16, 16, dtype=torch.complex64)
    if axis == "pe":
        x[..., 5, :] = 1.0
    else:
        x[..., :, 7] = 1.0
    moved = apply_degradation(name, x, 1.0, seed=3, axis=axis, max_amplitude_mm=4.0)
    still = apply_degradation(name, x, 1.0, seed=3, axis=other, max_amplitude_mm=4.0)
    assert float((moved - x).abs().max()) > 1e-2
    torch.testing.assert_close(still, x, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="axis must be one of"):
        apply_degradation(name, x, 0.5, seed=0, axis="kz")
