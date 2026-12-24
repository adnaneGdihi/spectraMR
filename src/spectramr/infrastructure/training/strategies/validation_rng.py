"""Fixed global-RNG draws for stochastic validation forwards."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch

from spectramr.core.seed_draws import seeded_host_rng
from spectramr.core.seeding import require_plan, rng_scope

__all__ = ["fixed_validation_draws"]


@contextlib.contextmanager
def fixed_validation_draws(device: torch.device, batch_idx: Any) -> Iterator[None]:
    """Pin global-RNG draws to the batch index, then restore the caller's RNG.

    A forward that samples from the global torch RNG scores the same validation
    batch differently on every pass, and best-checkpoint selection follows that
    noise. The seed is the run plan's ``validation_draw`` stream for this batch.
    """
    seed = require_plan().stream("validation_draw", "global_rng", int(batch_idx or 0))
    # Host RNGs too: the twin's per-call seed counts with Python's `random`.
    with rng_scope(device, seed), seeded_host_rng(seed):
        yield
