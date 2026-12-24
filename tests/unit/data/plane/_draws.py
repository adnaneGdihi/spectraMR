"""Helpers of the random-operation tests: parameter distributions, histories, twin replay."""

from __future__ import annotations

import numpy as np
import torch

from tests.unit.data.plane._cases import oracle_history, plane, subject


def over_samples(draw, n: int) -> list:
    """One draw per sample key: a sample's draws are fixed by its key, so a distribution spans keys."""
    s = subject(plane)
    out = []
    for i in range(n):
        s._plane_draws = 0
        with plane.draw_scope(i, seed=9):
            out.append(draw(s))
    return out


def _equal(u, v) -> bool:
    if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
        return np.array_equal(np.asarray(u), np.asarray(v))
    if isinstance(u, (tuple, list)) and isinstance(v, (tuple, list)):
        return len(u) == len(v) and all(_equal(x, y) for x, y in zip(u, v, strict=True))
    if isinstance(u, dict) and isinstance(v, dict):
        return u.keys() == v.keys() and all(_equal(u[k], v[k]) for k in u)
    return bool(u == v)


def same_history(a, b) -> bool:
    """Two histories hold the same transforms with equal arguments (arrays compared by value)."""
    return [n for n, _ in a] == [n for n, _ in b] and all(
        _equal(x, y) for (_, x), (_, y) in zip(a, b, strict=True)
    )


def replay_oracle(volumes, build):
    """torchio's output and the plane's replay of the twins torchio recorded."""
    want, history = oracle_history(volumes, build)
    assert history, "the oracle recorded no transform"
    s = subject(plane)
    for name, arguments in history:
        s = getattr(plane.transforms, name)(**arguments)(s)
    return s, want


def scoped(build, sample="s", seed=3, make=None):
    """``build(plane)`` on a fresh golden subject inside one draw scope."""
    with plane.draw_scope(sample, seed=seed):
        return build(plane)((make or subject)(plane))


def unchanged(a, b, keys=("image", "label")) -> bool:
    return all(torch.equal(a[k].data, b[k].data) for k in keys)
