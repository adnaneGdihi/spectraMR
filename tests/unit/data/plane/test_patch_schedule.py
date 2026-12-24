"""PatchSchedule: the handles are the patches the host queue pops, visits in first-need order."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.plane.patch_schedule import PatchSchedule
from spectramr.data.plane.shard import EpochShare

N = 7


def _queue(max_length, spv, *, shuffle=True, counts=None, share=None):
    subjects = [
        plane.Subject(t1=plane.ScalarImage(tensor=torch.full((1, 8, 8, 8), float(i))), i=i)
        for i in range(N)
    ]
    for subject, count in zip(subjects, counts or [], strict=False):
        subject.num_samples = count
    queue = plane.Queue(
        plane.SubjectsDataset(subjects), max_length, spv, plane.UniformSampler(4),
        shuffle_subjects=shuffle, shuffle_patches=shuffle, start_background=False,
    )  # fmt: skip
    if share is not None:
        queue.shard(share)
    return queue


def _popped(queue, n):
    """``(pass, subject, corner)`` of ``n`` host pops: the corner tells the draw index apart."""
    return [(p["i"], tuple(p[plane.LOCATION].tolist()[:3])) for p in (queue[0] for _ in range(n))]


def _corners(queue, handle):
    """The corner of ``handle`` on a subject whose chain drew nothing."""
    visit, k = handle
    with plane.draw_scope(f"patch:{visit.subject}", pass_index=visit.pass_index, seed=5):
        patches = list(queue.sampler(queue.subjects_dataset[visit.subject], k + 1))
    return tuple(patches[k][plane.LOCATION].tolist()[:3])


def _served(schedule, n):
    """``n`` handles, and the visits in the order they were announced."""
    out, visits, firsts = [], [], []
    while len(out) < n:
        if not schedule._ahead:
            visits += schedule.upcoming()
        patch, wanted = schedule.pop()
        out.append(patch)
        if wanted is not None:
            firsts.append(patch.visit)
            assert patch.index in wanted
    assert firsts == visits[: len(firsts)]
    return out


CASES = [(4, 3), (3, 3), (9, 2), (100, 4), (2, 1)]


@pytest.mark.parametrize("share", [None, EpochShare(1, 2, True)])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize(("max_length", "spv"), CASES)
def test_the_handles_are_the_host_queues_patches(max_length, spv, shuffle, share):
    n = 2 * N * spv + 1
    with plane.draw_scope("queue", seed=5):
        host = _queue(max_length, spv, shuffle=shuffle, share=share)
        want = _popped(host, n)
        handles = _served(PatchSchedule(_queue(max_length, spv, shuffle=shuffle, share=share)), n)
    assert [(h.visit.subject, _corners(host, h)) for h in handles] == want


def test_subjects_with_their_own_patch_count():
    counts = [1, 3, 2, 4, 1, 2, 3]
    with plane.draw_scope("queue", seed=5):
        host = _queue(5, 2, counts=counts)
        want = _popped(host, 2 * sum(counts))
        handles = _served(PatchSchedule(_queue(5, 2, counts=counts)), 2 * sum(counts))
    assert [(h.visit.subject, _corners(host, h)) for h in handles] == want


@pytest.mark.parametrize("served", [0, 1, 5, 20, 21, 22, 37])
@pytest.mark.parametrize(("max_length", "spv"), CASES)
def test_a_resume_gives_the_rest_and_cuts_only_what_is_left(max_length, spv, served):
    n = served + 2 * N * spv
    with plane.draw_scope("queue", seed=5):
        whole = _served(PatchSchedule(_queue(max_length, spv)), n)
        resumed = PatchSchedule(_queue(max_length, spv))
        resumed.advance(served)
        got, cut = [], {}
        while len(got) < n - served:
            if not resumed._ahead:
                resumed.upcoming()
            patch, wanted = resumed.pop()
            got.append(patch)
            if wanted is not None:
                cut[patch.visit] = list(wanted)
    assert got == whole[served:]
    before = set(whole[:served])
    for visit, wanted in cut.items():
        assert before.isdisjoint((visit, k) for k in wanted)
    with pytest.raises(RuntimeError, match="before its first patch"):
        resumed.advance(1)


def test_a_volume_with_more_patches_than_the_queue_is_refused_as_the_host_queue_does():
    with plane.draw_scope("queue", seed=5):
        for serve in (lambda q: q[0], PatchSchedule):
            with pytest.raises(ValueError, match="max_length=3 cannot hold the 4 patches"):
                serve(_queue(3, 4))


@pytest.mark.parametrize("popped", [0, 2, 7, 21, 25])
def test_a_closed_host_queue_goes_on_where_it_stood(popped):
    with plane.draw_scope("queue", seed=5):
        want = _popped(_queue(6, 3), 50)
        queue = _queue(6, 3)
        got = _popped(queue, popped)
        queue.close()
        queue.close()
        assert got + _popped(queue, 50 - popped) == want
