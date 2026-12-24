"""The two-sample Kolmogorov-Smirnov check the PDE tests compare draws with: the statistic and
the critical value at alpha = 0.001, as ``datasets/tests_pde.rs`` (``ks2``, ``ks2_bound``)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def ks2(a: Sequence[float], b: Sequence[float]) -> float:
    """The largest gap between the two empirical CDFs."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.abs(cdf_a - cdf_b).max())


def ks2_bound(n: int, m: int) -> float:
    """The critical value at alpha = 0.001 for samples of ``n`` and ``m``."""
    return 1.95 * ((n + m) / (n * m)) ** 0.5


def ks_exceeds(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether ``a`` and ``b`` differ in distribution at alpha = 0.001."""
    return ks2(a, b) > ks2_bound(len(a), len(b))
