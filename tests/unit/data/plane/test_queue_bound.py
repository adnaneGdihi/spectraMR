"""The bound of a device patch queue covers every stream its settings allow, and says what fits."""

from dataclasses import replace

import pytest

import spectramr.data.plane as plane
from spectramr.data.plane.patch_schedule import PatchSchedule
from spectramr.data.plane.queue_bound import QueueBound, queue_bound
from tests.unit.data.plane.test_patch_schedule import N, _queue


@pytest.mark.parametrize("batch", [1, 2, 5, 11])
@pytest.mark.parametrize(
    ("max_length", "spv", "counts"),
    [(12, 4, None), (3, 3, None), (4, 3, None), (100, 4, None), (2, 1, None), (6, 4, [1, 4] * 4)],
)
@pytest.mark.parametrize("start", [0, 9])
def test_no_stream_holds_more_than_the_bound(max_length, spv, counts, batch, start):
    queue = _queue(max_length, spv, counts=counts)
    bound = queue_bound(queue, batch, 2)
    held = most = volumes = 0
    with plane.draw_scope("queue", seed=5):
        schedule = PatchSchedule(queue)
        schedule.advance(start)
        for _ in range(4 * N * spv // batch):
            fresh = 0
            for _ in range(batch):
                if not schedule._unopened:
                    schedule.upcoming()
                _, wanted = schedule.pop()
                held += len(wanted or ())
                fresh += wanted is not None
            most, volumes = max(most, held), max(volumes, fresh)
            held -= batch
    assert 0 < most <= bound.held and 0 < volumes <= bound.volumes


def test_the_bound_counts_the_batches_ready_being_made_and_in_the_step():
    bound = QueueBound(max_length=8, per_volume=3, fewest=3, batch_size=2, ahead=2)
    assert bound.stamp() == {
        "max_patches_waiting": 11,
        "max_batches": 4,
        "max_patches": 19,
        "max_volumes": 2,
    }


def test_a_queue_that_does_not_fit_is_told_the_length_that_does():
    bound = QueueBound(max_length=100, per_volume=4, fewest=4, batch_size=2, ahead=2)
    ask = {"patch": 10, "volume": 50, "cut": 4, "copied": 1}
    whole = (bound.patches - 4) * 10 + 50
    assert bound.misfit(free=whole, **ask) is None
    text = bound.misfit(free=whole - 200, **ask)
    assert "queue_length of at most 80" in text
    assert replace(bound, max_length=80).misfit(free=whole - 200, **ask) is None
    assert replace(bound, max_length=81).misfit(free=whole - 200, **ask) is not None
    assert "samples_per_volume (now 4)" in bound.misfit(free=0, **ask)
