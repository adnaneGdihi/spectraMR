"""What the remaining Rician-noise copies compute, given one sigma and one noise draw.

Each copy is run as production runs it and compared with ``sqrt((x + s n1)^2 + (s n2)^2)``
on the two standard-normal fields it draws, reconstructed from its own RNG. The facts
pinned here decide which copies may share code without changing what any run draws.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.meta_evaluation.simulator import (
    _noise_sigma,
    degrade_rician_noise_std_scaled,
)
from spectramr.core.rician_noise import absolute_sigma_rician
from spectramr.infrastructure.physics.noise_simulation import NoiseSimulator
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair
from spectramr.models.generators import pmps_corruption_operators as pmps

pytestmark = pytest.mark.unit

SEED = 7


def _image(batch: int = 2) -> torch.Tensor:
    x = torch.rand(batch, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    x[:, :, :2, :2] = 0.0  # zero signal, where the copies are known to differ
    return x


def _rician(x: torch.Tensor, s, n1: torch.Tensor, n2: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((x + n1 * s) ** 2 + (n2 * s) ** 2)


def _global_pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(SEED)
    return torch.randn_like(x), torch.randn_like(x)


@pytest.mark.parametrize("sigma", [0.1, torch.tensor(0.1), torch.tensor([0.1])], ids=str)
def test_absolute_sigma_copies_draw_the_global_pair(sigma) -> None:
    # A float, a 0-d and a (1,) sigma draw the same fields in the same order.
    x = _image()
    torch.manual_seed(SEED)
    out = absolute_sigma_rician(x, sigma)
    assert torch.equal(out, _rician(x, 0.1, *_global_pair(x)))


def test_meta_eval_copy_draws_whole_fields_and_keeps_the_sign() -> None:
    x, theta = _image(), 0.5
    g = torch.Generator().manual_seed(SEED)
    out = degrade_rician_noise_std_scaled(x, theta, torch.Generator().manual_seed(SEED))
    s = _noise_sigma(x, theta)
    n1, n2 = torch.randn(x.shape, generator=g), torch.randn(x.shape, generator=g)
    rician = _rician(x, s, n1, n2)
    nonzero = x != 0
    assert torch.equal(out[nonzero], rician[nonzero])
    # sign(0) = 0: zero signal stays exactly zero, where every other copy returns |noise|.
    assert torch.all(out[~nonzero] == 0) and torch.all(rician[~nonzero] > 0)
    # Whole-field order (all of n1, then all of n2) is not the registry's per-sample order.
    p1, _ = per_sample_normal_pair(*x.shape, generator=torch.Generator().manual_seed(SEED))
    assert not torch.equal(n1, p1)


def test_noise_simulator_scales_by_root_two_and_draws_snr_first() -> None:
    x = _image()
    torch.manual_seed(SEED)
    out = NoiseSimulator(snr_range=(20.0, 20.0), noise_type="rician")(x)
    torch.manual_seed(SEED)
    torch.rand(x.shape[0], 1, 1, 1)  # the SNR draw comes before the noise
    n1, n2 = torch.randn_like(x), torch.randn_like(x)
    level = torch.quantile(x.abs().flatten(1), 0.95, dim=1).view(-1, 1, 1, 1)
    s = level / (10.0 ** (20.0 / 20.0) + 1e-8) / math.sqrt(2)
    closed = _rician(x, s, n1, n2)
    # Complex abs (a hypot), not sqrt of a sum of squares: equal to rounding, not bit for bit.
    torch.testing.assert_close(out, closed, rtol=1e-6, atol=1e-7)
    torch.manual_seed(SEED)
    assert not torch.equal(out, _rician(x, s, *_global_pair(x)))


def _previous_rician_noise_absolute_sigma(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    if sigma.ndim == 0:
        sigma = sigma.view(1)
    real = torch.randn_like(x) * sigma
    imag = torch.randn_like(x) * sigma
    return torch.sqrt((x + real).pow(2) + imag.pow(2))


def _previous_hf_forward(op: pmps.HFCorruptionOperator, x: torch.Tensor) -> torch.Tensor:
    mag = x.abs() if x.is_complex() else x
    noisy = _previous_rician_noise_absolute_sigma(mag, op.rician_sigma.abs())
    biased = pmps._smooth_bias_field(noisy, severity=op.bias_field_severity.abs())
    return pmps._random_fourier_shift(biased, op.motion_severity * 3.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.complex64])
def test_hf_operator_forward_equals_the_previous_body(dtype) -> None:
    # A 0-d sigma promotes a half-precision input differently from a (1,) one, so the dtype is pinned.
    op = pmps.HFCorruptionOperator(in_channels=1, out_channels=1)
    x = torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    x = torch.complex(x, x.flip(-1)) if dtype.is_complex else x.to(dtype)
    torch.manual_seed(SEED)
    new = op(x)
    torch.manual_seed(SEED)
    previous = _previous_hf_forward(op, x)
    assert new.dtype == previous.dtype
    assert torch.equal(new, previous)
