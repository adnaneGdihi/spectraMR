"""The eleven noise-family axes run on spectramr_io: domain, refusals, determinism, draws."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import (
    AcquisitionGeometry,
    AcquisitionMode,
    apply_degradation,
)
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

DETERMINISTIC = ("adc_clipping", "adc_quantization", "antialias_rolloff")
STOCHASTIC = (
    "complex_gaussian", "rician", "emi", "spike", "correlated_coil_noise", "emi_burst",
    "receiver_gain_drift", "coil_dropout",
)  # fmt: skip
AXES = DETERMINISTIC + STOCHASTIC


def _x(real: bool = False, batch: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    shape = (batch, 4, 32, 24)
    c = torch.randn(*shape, generator=g) + 1j * torch.randn(*shape, generator=g)
    return (c.abs() + 1.0) if real else (c + 2).to(torch.complex64)


@pytest.mark.parametrize("axis", AXES)
def test_float64_is_refused_by_name(axis):
    with pytest.raises(UnsupportedDegradationError, match=axis):
        apply_degradation(axis, _x().to(torch.complex128), 0.5, seed=1)


@pytest.mark.parametrize("axis", AXES)
def test_a_tensor_that_requires_grad_is_refused(axis):
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(axis, _x().requires_grad_(), 0.5, seed=1)


@pytest.mark.parametrize("real", [False, True], ids=["complex", "real"])
@pytest.mark.parametrize("axis", AXES)
def test_the_output_domain(axis, real):
    out = apply_degradation(axis, _x(real), 0.5, seed=2)
    assert out.shape == _x(real).shape and torch.isfinite(out).all()
    if axis == "rician":
        assert not out.is_complex() and float(out.min()) >= 0.0
    else:
        assert out.dtype == torch.complex64


@pytest.mark.parametrize("axis", AXES)
def test_the_same_seed_is_bitwise_identical(axis):
    x = _x()
    assert torch.equal(
        apply_degradation(axis, x, 0.5, seed=4), apply_degradation(axis, x, 0.5, seed=4)
    )


@pytest.mark.parametrize("axis", STOCHASTIC)
def test_a_stochastic_axis_differs_across_seeds(axis):
    x = _x()
    assert not torch.equal(
        apply_degradation(axis, x, 0.5, seed=4), apply_degradation(axis, x, 0.5, seed=5)
    )


@pytest.mark.parametrize("axis", DETERMINISTIC)
def test_a_deterministic_axis_ignores_the_seed(axis):
    x = _x()
    assert torch.equal(
        apply_degradation(axis, x, 0.5, seed=4), apply_degradation(axis, x, 0.5, seed=5)
    )


def test_rician_at_theta_zero_returns_its_complex_input_unchanged():
    x = _x()
    assert apply_degradation("rician", x, 0.0, seed=1) is x


def test_a_spike_draw_is_independent_per_batch_sample_and_per_slice():
    x = _x(batch=2)[:1].expand(2, -1, -1, -1).contiguous()
    out = apply_degradation("spike", x, 1.0, seed=3) - x
    assert not torch.equal(out[0], out[1])
    vol = _x(batch=1)[:, :, None, :, :].expand(-1, -1, 3, -1, -1).contiguous()
    geometry = AcquisitionGeometry(mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None)
    res = apply_degradation("spike", vol, 1.0, seed=3, geometry=geometry) - vol
    assert not torch.equal(res[:, :, 0], res[:, :, 1])


def test_correlated_coil_noise_takes_a_nested_sequence_or_a_tensor_covariance():
    x = _x()
    cov = [[1.0, 0.2, 0.0, 0.0], [0.2, 1.0, 0.2, 0.0], [0.0, 0.2, 1.0, 0.2], [0.0, 0.0, 0.2, 1.0]]
    as_list = apply_degradation("correlated_coil_noise", x, 0.5, seed=1, coil_covariance=cov)
    as_tensor = apply_degradation(
        "correlated_coil_noise", x, 0.5, seed=1, coil_covariance=torch.tensor(cov)
    )
    assert torch.equal(as_list, as_tensor)
    with pytest.raises(ValueError, match="n_coils"):
        apply_degradation("correlated_coil_noise", x, 0.5, seed=1, n_coils=3)


def test_an_emi_burst_sample_does_not_depend_on_its_batch_neighbours():
    x = _x(batch=2)
    both = apply_degradation("emi_burst", x, 0.7, seed=3)
    alone = apply_degradation("emi_burst", x[:1], 0.7, seed=3)
    torch.testing.assert_close(both[:1], alone, rtol=0, atol=1e-5)
