"""``seeded_host_rng`` (the scoped global RNG) and ``legacy_crc32_generator``."""

from __future__ import annotations

import random

import numpy as np
import torch

from spectramr.core.seed_draws import seeded_host_rng


def test_seeded_host_rng_seeds_inside_and_restores_the_outer_state():
    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)
    expected = (torch.rand(1).item(), random.random(), np.random.rand())
    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)
    with seeded_host_rng(99):
        inside = (torch.rand(1).item(), random.random(), np.random.rand())
    with seeded_host_rng(99):
        assert inside == (torch.rand(1).item(), random.random(), np.random.rand())
    assert (torch.rand(1).item(), random.random(), np.random.rand()) == expected


def test_legacy_crc32_generator_is_the_crc32_of_the_joined_keys() -> None:
    import zlib

    from spectramr.core.seed_draws import legacy_crc32_generator

    expected = torch.Generator().manual_seed(zlib.crc32(b"a|7|1"))
    assert torch.equal(torch.rand(3, generator=legacy_crc32_generator("a", 7, 1)), torch.rand(3, generator=expected))
