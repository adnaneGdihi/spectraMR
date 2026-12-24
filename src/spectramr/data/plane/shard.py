"""A data-parallel rank's share of a plane loader's epoch order.

The rule is ``spectramr_io``'s (``plane_shard``): every rank computes the same order, and rank
``r`` of ``w`` keeps positions ``r, r + w, ...``. The order and each sample's draws are keyed by
the run seed, the pass and the sample, never by the rank, so ``w`` ranks together serve the epoch
one rank would.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence, Sized
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

from torch.utils.data import Sampler

from spectramr.data.plane._native import native
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.resumable_sampler import SkipOnceMixin

__all__ = ["EpochShare", "ShardedOrder", "check_queue_share", "refuse_multi_domain_ranks"]

_ONE_RANK = "no per-rank share of a multi-domain order; run on one GPU (parallel.num_devices: 1)"


@dataclass(frozen=True)
class EpochShare:
    """Rank ``rank`` of ``world``. ``pad`` (training) repeats items from the head of the order
    until every rank serves as many; without it (evaluation) each item is served once."""

    rank: int
    world: int
    pad: bool

    def __post_init__(self) -> None:
        self.size(0)  # the native rule refuses a rank outside the world

    def size(self, n: int) -> int:
        """Items this rank serves of an epoch of ``n``."""
        return native.plane_shard_len(n, self.rank, self.world, self.pad)

    def select(self, order: Sequence[int]) -> list[int]:
        """This rank's items of ``order``, in order."""
        return native.plane_shard(list(order), self.rank, self.world, self.pad)


class ShardedOrder(SkipOnceMixin, Sampler[int]):
    """``share`` of the order ``base`` draws. A mid-epoch resume skips within the share."""

    def __init__(self, base: Sampler[int], share: EpochShare) -> None:
        self.base, self.share = base, share
        self._limit: int | None = None
        self._refuse_an_empty_share()

    def _items(self) -> int:
        whole = len(cast("Sized", self.base))
        return whole if self._limit is None else min(whole, self._limit)

    def _refuse_an_empty_share(self) -> None:
        """Raise on every rank alike: a rank with nothing to score would skip the collectives
        its peers wait in."""
        if not self.share.pad and self._items() < self.share.world:
            raise ValueError(
                f"{self._items()} evaluation item(s) for {self.share.world} data-parallel ranks: "
                "a rank would score nothing. Set validation.loader.shard_across_ranks: false, "
                "raise the validation cap, or use fewer ranks."
            )

    @contextmanager
    def limited(self, global_samples: int) -> Generator[None]:
        """Serve this rank's share of the first ``global_samples`` items of the whole order,
        the set one rank would score, for the life of the context."""
        self._limit = global_samples
        try:
            self._refuse_an_empty_share()
            yield
        finally:
            self._limit = None

    def __len__(self) -> int:
        return self.share.size(self._items())

    def __iter__(self) -> Iterator[int]:
        return self._skipped(iter(self.share.select(list(self.base)[: self._items()])))


def check_queue_share(share: EpochShare, patch_counts: set[int], *, fresh: bool) -> None:
    """Raise unless a patch queue whose subjects give ``patch_counts`` can serve ``share``."""
    if not fresh:
        raise RuntimeError(
            "a Queue is sharded once, before it serves a patch, and not over a subject sampler"
        )
    if not share.pad:
        raise ValueError("a Queue serves training patches: shard it with pad=True")
    if len(patch_counts) > 1:
        raise ValueError(
            f"subjects give different patch counts {sorted(patch_counts)}, so ranks would run "
            "different numbers of steps and hang; use one samples_per_volume"
        )


def refuse_multi_domain_ranks() -> None:
    """Refuse more than one data-parallel rank for a balanced or chained multi-domain loader."""
    from spectramr.core.parallel_groups import dp_world_size

    if dp_world_size() > 1:
        raise PlaneRefused("loader", "multi_domain_ranks", "world_size", _ONE_RANK)
