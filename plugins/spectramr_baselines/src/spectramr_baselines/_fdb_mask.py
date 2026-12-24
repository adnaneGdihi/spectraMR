"""The reverse schedule an FDB test mask has to survive.

The test mask is the cohort's rung mask, handed to the adapter per level; this module
sizes the reverse bridge for it and checks the bridge can run on it. Upstream's
``DiffusionBridge.create_mask`` (``utils/fdb.py``) removes the unacquired points in
``T`` rounds by rejection sampling outside a radius shrinking from ``max(H, W) / 2``
towards ``r_end``, and loops forever once a round has fewer eligible points than it
wants. :func:`check_bridge_feasible` replays that schedule and raises instead.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from fractions import Fraction

import numpy as np
import torch

#: ``create_mask``'s inner radius per ``data_type`` (``utils/fdb.py``).
BRIDGE_R_END = {"singlecoil": 3.0, "multicoil": 4.0}


def bridge_test_steps(train_steps: int, train_rate: int, test_rate: int | Fraction) -> int:
    """Reverse steps for a bridge trained at ``train_rate`` and tested at ``test_rate``.

    The paper's ``T_r = floor(T_f (R - 1) R' / ((R' - 1) R))``, which gives the README's
    ``--diffusion_steps 1500`` at R = 4 and 1750 at R = 8 for ``T_f = 1000``, R' = 2. A
    realised mask's R is ``H W / acquired``, passed as a :class:`~fractions.Fraction` so
    the floor is exact.
    """
    if train_rate <= 1 or test_rate <= 1:
        raise ValueError(
            f"FDB undersampling rates must exceed 1 (train {train_rate}, test {test_rate}): "
            "the step formula divides by R' - 1."
        )
    return int((train_steps * (test_rate - 1) * train_rate) // ((train_rate - 1) * test_rate))


def bridge_radii(height: int, width: int, steps: int, data_type: str) -> np.ndarray:
    """``create_mask``'s exclusion radius at each of its ``steps`` rounds, float64."""
    if data_type not in BRIDGE_R_END:
        raise ValueError(
            f"Unknown FDB data_type {data_type!r}; expected one of {sorted(BRIDGE_R_END)}."
        )
    r_start = max(height, width) / 2
    r_end = BRIDGE_R_END[data_type]
    t = np.arange(steps, dtype=np.float64)
    return r_start - t * (r_start - r_end) / steps


def _centre_distance_sq(height: int, width: int) -> np.ndarray:
    """``(x - rows/2)**2 + (y - cols/2)**2``, the centre ``create_mask`` measures from."""
    x = np.arange(height, dtype=np.float64)[:, None] - height / 2
    y = np.arange(width, dtype=np.float64)[None, :] - width / 2
    return x**2 + y**2


def check_bridge_feasible(mask: torch.Tensor, steps: int, data_type: str) -> None:
    """Raise if ``create_mask`` would spin forever on ``mask`` over ``steps`` rounds.

    Round ``t`` removes ``p = int(remaining / rounds_left)`` points, each an unacquired
    point outside radius ``r_t``. The eligible set only grows as ``r_t`` shrinks, so the
    schedule completes iff the removals through every round fit inside that round's
    eligible set.
    """
    m = mask.detach().cpu().numpy() != 0
    height, width = m.shape
    d2 = np.sort(_centre_distance_sq(height, width)[~m])
    radii = bridge_radii(height, width, steps, data_type)
    eligible = d2.size - np.searchsorted(d2, radii**2, side="left")
    remaining, left, removed = d2.size, steps, 0
    for t in range(steps):
        p = int(remaining / left)
        removed += p
        if removed > eligible[t]:
            raise ValueError(
                f"FDB's create_mask cannot finish on this mask: round {t} of {steps} needs "
                f"{removed} unacquired points outside radius {radii[t]:.2f}, and the mask "
                f"has {int(eligible[t])}. Upstream would loop forever here; acquire more "
                "of the centre or widen the density."
            )
        remaining -= p
        left -= 1


@contextlib.contextmanager
def seeded_numpy(seed: int) -> Iterator[None]:
    """Seed the global ``np.random`` that ``create_mask`` draws from, then restore it."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


__all__ = [
    "BRIDGE_R_END",
    "bridge_radii",
    "bridge_test_steps",
    "check_bridge_feasible",
    "seeded_numpy",
]
