"""``M4RawNoiseSampler`` lives in its own module and still draws R2R halves that cancel."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.m4raw_noise import M4RAW_NUM_COILS
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler


def _mask() -> torch.Tensor:
    return torch.ones(8, 8, dtype=torch.bool)


def test_recorrupt_halves_recombine_to_the_input():
    y = torch.randn(2, M4RAW_NUM_COILS, 8, 8, dtype=torch.complex64)
    gen = torch.Generator().manual_seed(0)
    first, second = M4RawNoiseSampler(alpha=2.0).recorrupt(y, _mask(), generator=gen)
    # input = y + a z and target = y - z / a, so input + a^2 target = (1 + a^2) y.
    assert torch.allclose((first + 4.0 * second) / 5.0, y, atol=1e-4)


def test_sampler_refuses_a_wrong_coil_count_and_a_non_bool_mask():
    sampler = M4RawNoiseSampler()
    with pytest.raises(ValueError, match="coil dimension"):
        sampler.sample((2, 1, 8, 8), _mask())
    with pytest.raises(TypeError, match="bool"):
        sampler.sample((2, M4RAW_NUM_COILS, 8, 8), torch.ones(8, 8))


def test_mean_variance_is_the_coil_averaged_covariance_diagonal():
    cov = torch.diag(torch.tensor([1.0, 3.0, 5.0, 7.0])).to(torch.complex64)
    assert M4RawNoiseSampler(covariance=cov).mean_variance == pytest.approx(4.0)
