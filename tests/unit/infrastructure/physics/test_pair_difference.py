"""The difference solve: debiasing gives back the matched filter on full data."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.pair_difference import PairDifference
from tests.unit.core.metrics.change_phantom import maps, repetitions


def _delta() -> torch.Tensor:
    a, b, _ = repetitions(2)
    return b - a


def test_full_sampling_returns_the_matched_filter() -> None:
    delta, s = _delta(), maps().expand(2, -1, -1, -1)
    ones = torch.ones(2, 1, *delta.shape[-2:])
    out = PairDifference("l1_wavelet", {"lam": 0.3})(delta, measured=ones, maps=s)
    combined = (s.conj() * ifft2c(delta)).sum(1, keepdim=True)
    torch.testing.assert_close(out, fft2c(s * combined), atol=1e-4, rtol=1e-3)


def test_without_debiasing_the_l1_solve_shrinks() -> None:
    delta, s = _delta(), maps().expand(2, -1, -1, -1)
    ones = torch.ones(2, 1, *delta.shape[-2:])
    raw = PairDifference("l1_wavelet", {"lam": 0.3}, debias=False)(delta, measured=ones, maps=s)
    full = PairDifference("l1_wavelet", {"lam": 0.3})(delta, measured=ones, maps=s)
    assert raw.abs().square().sum() < 0.7 * full.abs().square().sum()
