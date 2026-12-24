"""The registry Rician axis ``degrade_rician_noise``: seeded statistics, determinism, scale."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.degradations.slice2d.noise import degrade_rician_noise


def _rician_mean(nu: float, sigma: float) -> float:
    """``E|nu + sigma (n1 + i n2)|`` = ``sigma sqrt(pi/2) L_{1/2}(-nu^2 / 2 sigma^2)``."""
    x = -(nu**2) / (2.0 * sigma**2)
    z = torch.tensor(-x / 2.0, dtype=torch.float64)
    laguerre = (1.0 - x) * torch.special.i0e(z) - x * torch.special.i1e(z)
    return sigma * math.sqrt(math.pi / 2.0) * float(laguerre)


@pytest.mark.parametrize("theta", [0.5, 1.0])
def test_mean_matches_rician_theory_on_constant_image(theta: float) -> None:
    # A constant image has p99 == c, so sigma = theta * sigma_max * c exactly.
    c, sigma_max = 2.0, 1.0
    x = torch.full((2, 1, 64, 64), c)
    out = degrade_rician_noise(x, theta, seed=3, sigma_max=sigma_max)
    expected = _rician_mean(c, theta * sigma_max * c)
    assert out.mean().item() == pytest.approx(expected, rel=0.02)
    # The bias is what separates Rician from additive Gaussian noise.
    assert out.mean().item() > c * 1.05


def test_near_empty_image_stays_finite() -> None:
    x = torch.zeros(1, 1, 64, 64)
    x[..., :2, :2] = 1.0  # p99 of this image is 0 -> sigma clamps to the 1e-12 floor
    out = degrade_rician_noise(x, 1.0, seed=0)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, x, atol=1e-9, rtol=0.0)


def test_seeded_determinism_and_stream() -> None:
    x = torch.rand(2, 1, 16, 16) + 0.5
    a = degrade_rician_noise(x, 0.7, seed=11)
    assert torch.equal(a, degrade_rician_noise(x, 0.7, seed=11))
    assert not torch.equal(a, degrade_rician_noise(x, 0.7, seed=12))
    # Per-sample stream: sample 0 is the same draw whatever the batch size.
    assert torch.equal(a[:1], degrade_rician_noise(x[:1], 0.7, seed=11))


def test_does_not_touch_global_rng() -> None:
    x = torch.rand(1, 1, 8, 8) + 0.5
    before = torch.get_rng_state()
    degrade_rician_noise(x, 1.0, seed=5)
    assert torch.equal(before, torch.get_rng_state())


def test_shape_dtype_and_scale_invariance() -> None:
    x = torch.rand(2, 2, 16, 16) + 0.5
    out = degrade_rician_noise(x, 1.0, seed=1)
    assert out.shape == x.shape and out.dtype == torch.float32 and (out >= 0).all()
    scaled = degrade_rician_noise(1e-4 * x, 1.0, seed=1)
    torch.testing.assert_close(scaled, 1e-4 * out, rtol=1e-4, atol=0.0)


def test_complex_input_returns_noisy_magnitude_and_theta_zero_is_identity() -> None:
    xc = torch.complex(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8))
    assert degrade_rician_noise(xc, 0.0, seed=0) is xc
    out = degrade_rician_noise(xc, 1.0, seed=0)
    assert not out.is_complex()
    torch.testing.assert_close(out, degrade_rician_noise(xc.abs(), 1.0, seed=0))
