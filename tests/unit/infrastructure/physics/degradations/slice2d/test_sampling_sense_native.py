"""The sampling, SENSE and CS axes run on spectramr_io: contract, phase-encode axis and invariants.

Against the retired torch kernels ``gibbs`` agreed to a relative max of 1e-6 and the six stochastic
axes in the 16-seed distribution of mean magnitude and severity, the two Cartesian masks keeping the
same number of phase-encode lines, taken before the torch bodies were deleted (W3-8a).
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.catalogue import recon_cs, recon_sense
from spectramr.infrastructure.physics.degradations.catalogue.sense_core import alias_plan, gfactor
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.slice2d import (
    sampling_cartesian,
    sampling_vd_radial,
)
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError
from spectramr.infrastructure.physics.fft_ops import fft2c

MODULES = {
    "cartesian_undersamp": sampling_cartesian,
    "vd_cartesian": sampling_cartesian,
    "gibbs": sampling_cartesian,
    "vd_undersamp": sampling_vd_radial,
    "gfactor_noise": recon_sense,
    "pi_residual_aliasing": recon_sense,
    "cs_recon_artifacts": recon_cs,
}
STOCHASTIC = [a for a in MODULES if a != "gibbs"]


def _x(shape=(2, 4, 48, 40)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, dtype=torch.complex64)


def _kept(out: torch.Tensor) -> torch.Tensor:
    return fft2c(out).abs() > 1e-4


@pytest.mark.parametrize("axis", MODULES)
def test_the_registry_resolves_the_tagged_kernel(axis):
    fn = DEGRADATION_REGISTRY[axis].fn
    assert fn.__module__ == MODULES[axis].__name__
    assert native_axis_of(fn) == axis


@pytest.mark.parametrize("axis", MODULES)
def test_a_real_input_comes_back_complex_and_theta_zero_is_the_identity(axis):
    x = _x()
    assert apply_degradation(axis, x.real.contiguous(), 0.6, seed=1).dtype == torch.complex64
    torch.testing.assert_close(apply_degradation(axis, x, 0.0, seed=1), x, rtol=0, atol=0)


@pytest.mark.parametrize("axis", MODULES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.6, seed=0)


@pytest.mark.parametrize("axis", STOCHASTIC)
def test_the_seed_decides_the_draw(axis):
    x = _x()
    a = apply_degradation(axis, x, 0.8, seed=1)
    assert torch.equal(a, apply_degradation(axis, x, 0.8, seed=1))
    assert not torch.equal(a, apply_degradation(axis, x, 0.8, seed=2))


@pytest.mark.parametrize("axis", ["cartesian_undersamp", "vd_cartesian"])
def test_whole_phase_encode_lines_of_h_are_skipped_at_the_declared_rate(axis):
    kept = _kept(apply_degradation(axis, _x(), 1.0, seed=3, R_max=4.0))
    line = kept[0, 0, :, 0]
    assert torch.equal(kept, line.view(1, 1, -1, 1).expand_as(kept))
    assert int(line.sum()) == 48 // 4


def test_vd_undersamp_samples_points_and_keeps_the_dc_block():
    kept = _kept(apply_degradation("vd_undersamp", _x(), 1.0, seed=3, R_max=4.0))
    assert kept[..., 22:27, 18:23].all()
    assert abs(float(kept.float().mean()) - 0.25) < 0.05


def test_gibbs_keeps_the_central_disc_of_k_space():
    kept = _kept(apply_degradation("gibbs", _x(), 1.0, seed=0, truncation_fraction=0.3))
    assert kept[..., 24, 20].all() and not kept[..., 0, :].any() and not kept[..., 0].any()


def test_gfactor_noise_std_follows_the_g_map_of_aliasing_along_h():
    x = _x((1, 4, 48, 40))
    maps = _x((1, 4, 48, 40))
    g = gfactor(maps.unsqueeze(2), alias_plan((1, 48), 2, 1, 0, x.device), None)[0, 0, 0]
    n = torch.stack(
        [apply_degradation("gfactor_noise", x, 1.0, seed=s, coil_maps=maps) - x for s in range(24)]
    )
    sigma = 0.1 * torch.quantile(x.abs(), 0.99)
    ratio = n.abs().square().mean((0, 1, 2)) / (sigma * g).square() / 2.0
    assert abs(float(ratio.mean()) - 1.0) < 0.05
    assert abs(float(ratio[g > g.median()].mean()) - 1.0) < 0.07


@pytest.mark.parametrize(("axis", "coils"), [("gfactor_noise", 8), ("pi_residual_aliasing", 4)])
def test_the_covariance_may_be_a_nested_sequence(axis, coils):
    x = _x()
    a = apply_degradation(axis, x, 0.5, seed=1, coil_covariance=torch.eye(coils).tolist())
    torch.testing.assert_close(a, apply_degradation(axis, x, 0.5, seed=1), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("axis", "bad", "match"),
    [
        ("gfactor_noise", {"acceleration": (1.5, 1)}, "whole number"),
        ("pi_residual_aliasing", {"caipi_shift": -1}, "caipi_shift"),
        ("cs_recon_artifacts", {"iterations": 0}, "iterations"),
        ("gibbs", {"truncation_fraction": 0.3, "min_truncation_radius": 0.5}, "cannot be combined"),
    ],
)
def test_a_bad_option_is_refused_by_name(axis, bad, match):
    with pytest.raises(ValueError, match=match):
        apply_degradation(axis, _x(), 0.5, seed=0, **bad)


def test_gibbs_still_refuses_a_misspelt_option_on_a_volume():
    geom = AcquisitionGeometry(mode=AcquisitionMode.VOLUME_3D, voxel_mm=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="truncation_fracton"):
        apply_degradation(
            "gibbs", _x((1, 1, 4, 16, 16)), 0.5, geometry=geom, truncation_fracton=0.3
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("axis", MODULES)
def test_cuda_runs_on_the_device_and_is_deterministic(axis):
    x = _x().cuda()
    out = apply_degradation(axis, x, 0.6, seed=3)
    assert out.device == x.device and out.shape == x.shape
    assert torch.equal(out, apply_degradation(axis, x, 0.6, seed=3))
