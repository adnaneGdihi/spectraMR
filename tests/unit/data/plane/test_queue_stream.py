"""Patch-position arithmetic of a seeded queue (``locate``) and the plane ``Queue``'s skip.

Every voxel value encodes ``(subject, position)``, so a patch's first voxel names which subject
it came from and where it was cut. ``max_length=8`` with ``samples_per_volume=3`` leaves an
incomplete subject across refills.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.queue_stream import locate, subject_order
from tests.unit.data.plane._cases import plane

SPV, LENGTH = 3, 8


def _queue(*, workers: int = 0):
    grid = torch.arange(16 * 16, dtype=torch.float32).view(1, 16, 16, 1)
    subjects = [plane.Subject(image=plane.ScalarImage(tensor=grid + 1000 * i)) for i in range(9)]
    return plane.Queue(
        plane.SubjectsDataset(subjects),
        max_length=LENGTH,
        samples_per_volume=SPV,
        sampler=plane.UniformSampler((4, 4, 1)),
        num_workers=workers,
        start_background=False,
    )


def _pops(queue, n: int) -> list[int]:
    return [int(queue[0]["image"].data[0, 0, 0, 0]) for _ in range(n)]


def test_a_refill_leaves_every_global_rng_as_it_found_it() -> None:
    with plane.draw_scope("queue", seed=21):
        queue = _queue()
        torch.manual_seed(5)
        before = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
        _pops(queue, 1)
    assert torch.equal(torch.get_rng_state(), before[0])
    assert random.getstate() == before[1]
    assert (np.random.get_state()[1] == before[2]).all()


def test_advancing_by_any_count_lands_on_the_same_patch() -> None:
    """Every third target over three passes, at the bare queue."""
    with plane.draw_scope("queue", seed=21):
        reference = _pops(_queue(), 60)
        for target in range(0, 50, 3):
            queue = _queue()
            queue.advance_patches(target)
            assert _pops(queue, 10) == reference[target : target + 10], target


def test_advancing_after_pops_counts_from_the_served_position() -> None:
    with plane.draw_scope("queue", seed=21):
        reference = _pops(_queue(), 30)
        queue = _queue()
        head = _pops(queue, 5)
        queue.advance_patches(12)
        assert head == reference[:5]
        assert _pops(queue, 10) == reference[17:27]


def test_locate_finds_the_carry_and_the_pass() -> None:
    order = list(range(4))
    start = locate(9, max_length=5, num_subjects=4, counts=[3] * 4, order_of=lambda p: order)
    # Refills: [s0 3 + s1 2] [s1 1 + s2 3 + s3 1 (pass ends)] -> patch 9 is in refill 1.
    assert (start.fill, start.pass_index, start.position, start.carry, start.skip) == (
        1,
        0,
        2,
        1,
        4,
    )


def test_pass_orders_are_seeded_per_pass() -> None:
    a = subject_order(50, plan=SeedPlan(master=1), pass_index=0, shuffle=True)
    assert a == subject_order(50, plan=SeedPlan(master=1), pass_index=0, shuffle=True)
    assert a != subject_order(50, plan=SeedPlan(master=1), pass_index=1, shuffle=True)
    assert subject_order(5, plan=SeedPlan(master=1), pass_index=3, shuffle=False) == list(range(5))


def test_a_worker_loaded_queue_resumes_mid_pass_with_a_carry() -> None:
    """Production arms load subjects in workers; 13 lands mid-pass, after a carried subject."""
    start = locate(
        13, max_length=LENGTH, num_subjects=9, counts=[SPV] * 9, order_of=lambda p: list(range(9))
    )
    assert start.carry and 0 < start.position < 9 and start.skip
    with plane.draw_scope("queue", seed=21):
        reference_queue = _queue(workers=2)
        resumed = _queue(workers=2)
        try:
            reference = _pops(reference_queue, 23)
            resumed.advance_patches(13)
            assert _pops(resumed, 10) == reference[13:23]
        finally:
            reference_queue.close()
            resumed.close()
