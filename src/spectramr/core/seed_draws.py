"""Host-side generators and scoped global-RNG seeding."""

from __future__ import annotations

import random
import zlib
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

__all__ = ["fixture_rng", "legacy_crc32_generator", "seeded_host_rng"]


def legacy_crc32_generator(*keys: object) -> torch.Generator:
    """CPU generator seeded with ``zlib.crc32`` of the ``|``-joined keys: the rep-mask scheme.

    Legacy by design: ``complementary_rep_masking`` has drawn its masks this way since before the
    seed handler, and ``test_cartesian_1d_masks_are_the_historic_masks`` pins them. Changing the
    formula changes the masks of every arm that uses rep masking, so it stays as is.
    """
    token = "|".join(str(k) for k in keys).encode()
    return torch.Generator().manual_seed(zlib.crc32(token))


def fixture_rng(seed: int) -> np.random.Generator:
    """NumPy generator for a synthetic example or fixture: ``default_rng(seed)``, drawn at the owner."""
    return np.random.default_rng(int(seed))


@contextmanager
def seeded_host_rng(seed: int) -> Iterator[None]:
    """Seed torch's CPU, Python's and NumPy's global RNGs for a block, then restore them."""
    states = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    torch.default_generator.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        yield
    finally:
        torch.set_rng_state(states[0])
        random.setstate(states[1])
        np.random.set_state(states[2])
