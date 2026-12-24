"""Parity checks between a retired torch kernel and its spectramr_io replacement.

``assert_ulp_parity`` is for deterministic axes (both sides draw nothing); ``assert_distribution_parity``
for stochastic ones, whose native counter-based stream cannot match a torch generator bitwise.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = ["assert_distribution_parity", "assert_ulp_parity", "draw_stats"]

Draw = Callable[[int], torch.Tensor]


def assert_ulp_parity(got: torch.Tensor, want: torch.Tensor, rtol: float = 1e-6) -> None:
    """Same dtype and shape; the largest difference is within ``rtol`` of the largest value."""
    assert got.dtype == want.dtype and got.shape == want.shape
    scale = float(want.abs().max())
    assert float((got - want).abs().max()) <= rtol * max(scale, 1e-30)


def draw_stats(draw: Draw, x: torch.Tensor, n: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std over ``n`` seeds of (mean magnitude, relative error to ``|x|``)."""
    rows = []
    for seed in range(n):
        out = draw(seed)
        out = out.abs() if out.is_complex() else out
        rows.append([float(out.mean()), float((out - x.abs()).norm() / x.abs().norm())])
    t = torch.tensor(rows)
    return t.mean(0), t.std(0)


def assert_distribution_parity(
    native: Draw, reference: Draw, x: torch.Tensor, n: int = 16, mean_tol: float = 0.06
) -> None:
    """The two seeded draws agree on mean magnitude and on the severity they impose."""
    r_mean, r_sd = draw_stats(reference, x, n)
    n_mean, n_sd = draw_stats(native, x, n)
    assert abs(float(n_mean[0] / r_mean[0]) - 1) < mean_tol
    slack = 0.1 * float(r_mean[1]) + 3 * float(max(r_sd[1], n_sd[1])) / n**0.5
    assert abs(float(n_mean[1] - r_mean[1])) < slack
