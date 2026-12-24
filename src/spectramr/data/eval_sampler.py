"""Validation sampler for data-parallel ranks: each sample is scored exactly once.

``DistributedSampler`` pads the shorter shares by repeating indices, and a metric
summed over the ranks then counts those samples twice. This sampler never repeats,
so uneven shares are possible; a run whose forward is a collective (FSDP, ZeRO-3)
cannot use it, because ranks with different batch counts would hang.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from torch.utils.data import Sampler


class ShardedEvalSampler(Sampler[int]):
    """Rank ``r`` of ``num_replicas`` visits indices ``r, r + W, ...`` in dataset order."""

    def __init__(self, length: int, *, rank: int, num_replicas: int) -> None:
        super().__init__()
        if length < 0:
            raise ValueError(f"length must be non-negative, got {length}.")
        if num_replicas < 1 or not 0 <= rank < num_replicas:
            raise ValueError(f"rank={rank} is outside num_replicas={num_replicas}.")
        self._length, self._rank, self._replicas = length, rank, num_replicas
        self._indices = range(rank, length, num_replicas)

    @contextmanager
    def limited(self, global_samples: int) -> Generator[None]:
        """Restrict every rank to its share of the first ``global_samples`` indices.

        The capped set is the one a single-rank pass would score, whatever the world size;
        a per-rank cap would cover ``W`` times as many samples on ``W`` ranks.
        """
        if global_samples < 0:
            raise ValueError(f"global_samples must be non-negative, got {global_samples}.")
        full = self._indices
        self._indices = range(self._rank, min(self._length, global_samples), self._replicas)
        try:
            yield
        finally:
            self._indices = full

    def __iter__(self):
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)
