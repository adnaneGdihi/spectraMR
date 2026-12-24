"""``teichmuller_degrade``: the Beltrami endpoint and the mu-gated k-space attenuation."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.teichmuller_degrade import (
    radial_beltrami_endpoint,
    sfc_degrade,
)


def test_the_endpoint_stays_inside_the_unit_ball() -> None:
    mu = radial_beltrami_endpoint(16, 0.5, device=torch.device("cpu"))
    assert mu.shape == (16, 16)
    assert float(mu.abs().max()) <= 0.5 + 1e-6


def test_zero_mu_is_the_identity() -> None:
    x = torch.randn(2, 3, 8, 8)
    out = sfc_degrade(x, torch.zeros(8, 8, dtype=torch.complex64))
    torch.testing.assert_close(out, x, atol=1e-5, rtol=1e-5)
