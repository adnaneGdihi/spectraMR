"""The transmit, metal and sequence axes run on spectramr_io: parity, contract, determinism.

Against the retired torch 2-D kernels the deterministic axes agreed to a relative max of 6e-7 and
the stochastic ones in the distribution of mean magnitude and severity, taken before the switch.
The torch volume kernels remain, so the deterministic parity is kept against them at one slice.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.catalogue import (
    sequence_fov,
    sequence_offres,
    sequence_t1,
    sequence_tse,
    transmit,
    transmit_prep,
    transmit_sar,
)
from spectramr.infrastructure.physics.degradations.catalogue.motion_timing import run_as_volume
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError
from tests.utils.degradation_parity import assert_ulp_parity

VOLUME = {
    "dielectric_b1": transmit.dielectric_b1_volume,
    "imperfect_inversion": transmit_prep.imperfect_inversion_volume,
    "sar_limited_flip": transmit_sar.sar_limited_flip_volume,
    "fov_foldover": sequence_fov.fov_foldover_volume,
    "tse_t2_blur": sequence_tse.tse_t2_blur_volume,
    "t1_shot_blur": sequence_t1.t1_shot_blur_volume,
}
STOCHASTIC = ("b1_transmit", "imperfect_fat_sat", "metal_artifact", "offres_blur_noncartesian")
AXES = (*VOLUME, *STOCHASTIC)
REAL_STAYS_REAL = {
    "b1_transmit",
    "dielectric_b1",
    "imperfect_fat_sat",
    "imperfect_inversion",
    "metal_artifact",
    "fov_foldover",
}


def _x(complex_: bool = True) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 24), indexing="ij")
    disk = ((yy**2 + xx**2) < 0.5).float()
    mag = disk * (1.0 + 0.2 * torch.rand(2, 2, 32, 24, generator=g))
    return torch.polar(mag, 0.5 * yy.expand_as(mag).contiguous()) if complex_ else mag


def _kw(axis: str) -> dict[str, Any]:
    if axis != "imperfect_inversion":
        return {}
    t1 = torch.linspace(300, 2000, 32 * 24).reshape(1, 1, 32, 24)
    return {"ti_ms": 400.0, "qmaps": {"t1": t1, "pd": torch.ones(1, 1, 32, 24)}}


@pytest.mark.parametrize("axis", AXES)
def test_the_registry_resolves_the_tagged_kernel(axis):
    assert native_axis_of(DEGRADATION_REGISTRY[axis].fn) == axis


@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("theta", [0.3, 1.0])
@pytest.mark.parametrize("axis", VOLUME)
def test_a_deterministic_axis_matches_the_torch_volume_kernel_at_one_slice(axis, theta, complex_):
    x, kw = _x(complex_), _kw(axis)
    vkw: dict[str, Any] = dict(kw)
    if "qmaps" in kw:
        vkw["qmaps"] = {k: v.unsqueeze(2) for k, v in kw["qmaps"].items()}
    want = run_as_volume(VOLUME[axis], x, theta, 0, **vkw)
    assert_ulp_parity(apply_degradation(axis, x, theta, seed=0, **kw), want, rtol=2e-6)


@pytest.mark.parametrize("axis", AXES)
def test_the_output_domain_of_a_real_input(axis):
    out = apply_degradation(axis, _x(False), 0.6, seed=1, **_kw(axis))
    assert out.dtype == (torch.float32 if axis in REAL_STAYS_REAL else torch.complex64)


@pytest.mark.parametrize("axis", AXES)
def test_grad_and_double_precision_are_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.6, seed=0, **_kw(axis))
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.6, seed=0, **_kw(axis))


@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_leaves_the_input_unchanged(axis):
    x = _x()
    out = apply_degradation(axis, x, 0.0, seed=3, **_kw(axis))
    torch.testing.assert_close(out, x, rtol=0, atol=1e-6)


@pytest.mark.parametrize("axis", STOCHASTIC)
def test_a_stochastic_axis_is_seeded_and_moves_with_the_seed(axis):
    x = _x()
    a = apply_degradation(axis, x, 0.8, seed=1)
    assert torch.equal(a, apply_degradation(axis, x, 0.8, seed=1))
    assert not torch.equal(a, apply_degradation(axis, x, 0.8, seed=2))


@pytest.mark.parametrize("supplied", [False, True], ids=["default_traj", "supplied_traj"])
def test_offres_tensor_inputs_match_the_torch_volume_kernel_at_one_slice(supplied):
    x = _x()
    kw: dict[str, Any] = {
        "b0_map_hz": torch.linspace(-1, 1, 32).view(1, 1, 32, 1).expand(1, 1, 32, 24)
    }
    vkw: dict[str, Any] = {"b0_map_hz": kw["b0_map_hz"].unsqueeze(2)}
    if supplied:  # a supplied map: without one the two kernels draw their own field
        traj, t_unit = sequence_offres.default_trajectory(32, 24, n_spokes=20)
        readout = {"trajectory": traj, "readout_times_s": t_unit * 8e-3}
        kw.update(readout)
        vkw.update(readout)
    want = run_as_volume(sequence_offres.offres_blur_volume, x, 0.6, 0, **vkw)
    got = apply_degradation("offres_blur_noncartesian", x, 0.6, seed=0, **kw)
    assert_ulp_parity(got, want, rtol=2e-6)
