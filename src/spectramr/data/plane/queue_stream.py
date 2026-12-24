"""Where a seeded patch-queue stream stands after n patches.

``tio.Queue`` draws its subject permutation, its worker base seed, its patch positions
and its buffer shuffle from the global torch RNG in the main process, interleaved with
the training step's own draws, so the order is a function of everything the run did
before it. A seeded queue draws each subject pass from a generator of the plan's
``data_queue`` stream at ``("pass", pass)`` and each refill from ``("fill", refill)``. The
stream is then a pure function of the seed, and :func:`locate` finds the refill that
holds patch ``n`` from the per-subject patch counts alone, without loading a subject.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan, seeded_randperm

__all__ = ["FILL", "PASS", "FillStart", "locate", "subject_order"]

PASS = "pass"
FILL = "fill"


def subject_order(
    num_subjects: int, *, plan: SeedPlan, pass_index: int, shuffle: bool, sampler: Any = None
) -> list[int]:
    """Dataset indices of subject pass ``pass_index``, in draw order.

    A sharded queue's ``DistributedSampler`` gives the rank's share for that epoch;
    otherwise the permutation comes from the plan's ``data_queue`` stream at ``(PASS, pass_index)``.
    """
    if sampler is not None:
        sampler.set_epoch(pass_index)
        return [int(i) for i in sampler]
    if not shuffle:
        return list(range(num_subjects))
    return seeded_randperm(num_subjects, plan.stream(SeedStream.DATA_QUEUE, PASS, pass_index)).tolist()


@dataclass(frozen=True)
class FillStart:
    """The queue state just before the refill that holds the target patch.

    ``pass_index`` is -1 before the first pass; ``position`` counts the subjects of
    that pass already drawn; ``carry`` is the number of patches the last drawn subject
    still owes (``tio.Queue``'s incomplete subject); ``skip`` is how many patches of
    this refill were already served.
    """

    fill: int
    pass_index: int
    position: int
    carry: int
    skip: int


def locate(
    target: int,
    *,
    max_length: int,
    num_subjects: int,
    counts: Sequence[int],
    order_of: Callable[[int], list[int]],
) -> FillStart:
    """Replay ``tio.Queue._fill``'s bookkeeping until the refill holding patch ``target``.

    Args:
        target: patches served before the one to serve next.
        max_length: the queue's ``max_length``.
        num_subjects: subjects per pass (``tio.Queue.num_subjects``).
        counts: patches drawn per subject, by dataset index.
        order_of: the dataset indices of pass ``p``.
    """
    served, fill, pass_index, position, carry = 0, 0, -1, num_subjects, 0
    order: list[int] = []
    while True:
        start = (pass_index, position, carry)
        size, carry = carry, 0
        while True:
            if position >= num_subjects:
                pass_index, position = pass_index + 1, 0
                order = order_of(pass_index)
            count = counts[order[position]]
            position += 1
            free = max_length - size
            if free < count:
                carry = count - free
            size += min(count, free)
            if size >= max_length or position >= num_subjects:
                break
        if size <= 0:
            raise ValueError("a queue refill drew no patch: every subject has 0 samples")
        if served + size > target:
            return FillStart(fill, *start, skip=target - served)
        served += size
        fill += 1
