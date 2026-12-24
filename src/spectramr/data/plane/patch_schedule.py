"""The patch stream of a :class:`Queue` as handles: which patch of which visit each pop serves.

A pop's patch is fixed by the subjects' patch counts, the subject order and the fill's shuffle, none
of which reads a voxel. ``PatchSchedule`` runs the queue's own bookkeeping (``Queue`` over
``native.PlaneQueue``) on :class:`Patch` handles, one subject pass ahead, so the device route knows
the order in which volumes are first needed before it loads one. Loading them in that order leaves
every draw as it is: they are keyed by the pass and the subject, not by the load order.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterator
from typing import Any, NamedTuple

from spectramr.data.plane import draws
from spectramr.data.plane._native import native

__all__ = ["Patch", "PatchSchedule", "Visit"]


class Visit(NamedTuple):
    """One subject of one subject pass: loaded, transformed and cut once."""

    pass_index: int
    subject: int


class Patch(NamedTuple):
    """The ``index``-th sampler draw of ``visit``."""

    visit: Visit
    index: int


class _HandleVisits:
    """What ``Queue`` reads of a subject loader, giving a visit's handles instead of its voxels."""

    def __init__(self, queue: Any, counts: list[int], pass_index: int, only: Any) -> None:
        self.sampler, self._queue, self._pass = self, queue, pass_index
        self._counts, self._only, self._start = counts, only, 0

    def skip_next_epoch(self, subjects: int) -> None:
        self._start = subjects

    def __iter__(self) -> Iterator[list[Patch]]:
        order = self._only
        if order is None:
            seed = draws.loader_seed(self._queue.draw_role)
            order = self._queue._pass_order(self._pass, seed)
        for subject in order[self._start :]:
            visit = Visit(self._pass, subject)
            yield [Patch(visit, k) for k in range(self._counts[subject])]


class PatchSchedule:
    """The patches ``queue`` would serve from its start, in order."""

    def __init__(self, queue: Any) -> None:
        plan = copy.copy(queue)
        plan._subjects_iterable, plan._core = None, native.PlaneQueue()
        plan.pass_index, plan._served, plan.device_visits = -1, 0, None
        counts = [queue._get_subject_num_samples(s) for s in queue.subjects_dataset.dry_iter()]
        if counts and max(counts) > queue.max_length:  # the host visit's own refusal
            raise ValueError(
                f"Queue max_length={queue.max_length} cannot hold the {max(counts)} patches "
                "sampled from one volume: raise max_length or lower samples_per_volume"
            )
        plan._subject_loader = lambda index, sampler=None: _HandleVisits(
            plan, counts, index, sampler
        )
        self._plan = plan
        self._ahead: deque[Patch] = deque()
        #: The patches of each scheduled visit that are not served yet.
        self._left: dict[Visit, list[int]] = {}
        self._unopened: set[Visit] = set()
        self._started = False

    def advance(self, patches: int) -> None:
        """Continue ``patches`` further on, as ``Queue.advance_patches`` does; before any pop."""
        if self._started:
            raise RuntimeError("a patch schedule is advanced before its first patch is served")
        self._plan.advance_patches(patches)

    def upcoming(self) -> list[Visit]:
        """Schedule the rest of the subject pass, or the next one at its end; the visits it adds, in
        the order their first patch is served."""
        self._started = True
        plan, new = self._plan, []
        while not new or plan.num_patches or plan._num_sampled_subjects < plan.num_subjects:
            new.append(plan[0])
        carried = plan._core.__reduce__()[2][1]  # served in the next pass, cut with this one
        known, visits = set(self._left), []
        for visit, index in (*new, *carried):
            if visit in known:
                continue
            if visit not in self._left:
                visits.append(visit)
            self._left.setdefault(visit, []).append(index)
        self._ahead.extend(new)
        self._unopened.update(visits)
        return visits

    def pop(self) -> tuple[Patch, list[int] | None]:
        """The next patch and, when it is the first of its visit, the draws of the visit to cut (a
        resume starts after some of them)."""
        patch = self._ahead.popleft()
        left = self._left.pop(patch.visit)
        if len(left) > 1:
            self._left[patch.visit] = [k for k in left if k != patch.index]
        if patch.visit not in self._unopened:
            return patch, None
        self._unopened.remove(patch.visit)
        return patch, left

    def waiting(self, visit: Visit) -> bool:
        """Whether a scheduled patch of ``visit`` is still to be served."""
        return visit in self._left
