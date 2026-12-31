"""Training samplers whose epoch order is a function of (seed, epoch), and that resume mid-epoch.

A resumed run restarts its iterator at batch 0 of the epoch it was in, so without help it
replays the batches that epoch had already served. Two things are needed to continue the
epoch instead: the order must not depend on when ``iter(loader)`` is called (a plain
``shuffle=True`` loader draws its permutation from the global torch RNG at that moment), and
the already-served prefix must be dropped before any sample is loaded.
:class:`SkipOnceMixin` drops it at sampler level, so the dataset never sees those indices.

DataLoader worker RNG streams are not restored: the order is reproduced, while per-worker
augmentation draws for the rest of the resumed epoch differ from the uninterrupted run's.
A patch-queue loader is continued by ``advance_patches`` instead (``queue_stream``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from itertools import islice
from typing import Any

from torch.utils.data import SequentialSampler
from torch.utils.data.distributed import DistributedSampler

logger = logging.getLogger(__name__)

__all__ = [
    "ResumableDistributedSampler",
    "ResumableSequentialSampler",
    "SkipOnceMixin",
    "skip_consumed_batches",
]


class SkipOnceMixin:
    """Drop the first ``n`` indices of the next epoch only; the epoch after is whole."""

    _skip_next: int = 0
    _take_next: int | None = None

    def skip_next_epoch(self, samples: int, take: int | None = None) -> None:
        """Make the next ``__iter__`` start ``samples`` indices into its epoch order, and serve
        ``take`` of them (``None``: the rest)."""
        samples, size = int(samples), len(self)  # type: ignore[arg-type]
        if not 0 <= samples <= size:
            raise ValueError(f"cannot skip {samples} of an epoch of {size} samples")
        self._skip_next, self._take_next = samples, take

    def _skipped(self, order: Iterator[int]) -> Iterator[int]:
        skip, take = self._skip_next, self._take_next
        self._skip_next, self._take_next = 0, None
        if take is not None:
            return islice(order, skip, skip + take)
        return islice(order, skip, None) if skip else order


class ResumableDistributedSampler(SkipOnceMixin, DistributedSampler):
    """``DistributedSampler`` (seeded per epoch) that can start the next epoch mid-way.

    With ``num_replicas=1, rank=0`` it is the single-process training shuffle: the same
    permutation for the same ``(seed, epoch)`` whenever the iterator is built.
    """

    def __iter__(self) -> Iterator[int]:
        return self._skipped(iter(super().__iter__()))


class ResumableSequentialSampler(SkipOnceMixin, SequentialSampler):
    """In-order indices that can start the next epoch mid-way: a patch queue's outer loader.

    The queue ignores the index; the skip only shortens the resumed epoch, so its
    boundary falls where the uninterrupted run's did.
    """

    def __iter__(self) -> Iterator[int]:
        return self._skipped(iter(super().__iter__()))


def skip_consumed_batches(loader: Any, batches: int, *, served_batches: int | None = None) -> bool:
    """Make ``loader``'s next epoch skip its first ``batches`` batches at sampler level.

    A patch queue's stream runs across epochs, so the queue is advanced past every
    batch the run served (``served_batches``) before its epoch is shortened. Returns
    whether the resume continues the interrupted order. A loader that cannot skip (a
    custom batch sampler) replays the prefix; that is logged, never silent.
    """
    own = getattr(loader, "skip_next_batches", None)
    if callable(own):
        own(max(0, batches))
        logger.info("[Resume] skipping the %d batch(es) the resumed epoch already served", batches)
        return True
    sampler = getattr(loader, "sampler", None)
    batch_size = getattr(loader, "batch_size", None)
    advance = getattr(getattr(loader, "dataset", None), "advance_patches", None)
    if callable(advance) and served_batches is not None and batch_size is not None:
        if served_batches > 0:
            advance(int(served_batches) * int(batch_size))
            logger.info(
                "[Resume] the patch queue continues after %d served batch(es)", served_batches
            )
    elif callable(advance) and batches > 0:
        logger.warning(
            "[Resume] the patch queue was not told how many batches the run served, so it "
            "restarts its stream and the resumed epoch replays its first %d batch(es).",
            batches,
        )
        return False
    if batches <= 0:
        return True
    if not isinstance(sampler, SkipOnceMixin) or batch_size is None:
        logger.warning(
            "[Resume] the train loader's sampler (%s, batch_size=%s) cannot skip at sampler "
            "level, so the resumed epoch replays its first %d batch(es).",
            type(sampler).__name__,
            batch_size,
            batches,
        )
        return False
    sampler.skip_next_epoch(batches * int(batch_size))
    logger.info("[Resume] skipping the %d batch(es) the resumed epoch already served", batches)
    return True
