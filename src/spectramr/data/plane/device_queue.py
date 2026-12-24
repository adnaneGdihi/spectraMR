"""The patch queue's route when the transform chain runs on the device.

A raw volume is copied to the device when the first of its patches is to be served, goes through the
whole chain once, is cut there into patches that stay until their pop, and is freed.
:class:`PatchSchedule` gives the order, so patches, corners, counts and resume points are the host
queue's for the same seed. Corners need no voxel: they are drawn on the host from the draw counters
the chain leaves (``UniformSampler``); a sampler that reads a voxel map keeps the host queue.
Equivalence: the host queue's batches, within each stage's declared device bound.
Peak device memory: :class:`QueueBound`, plus one volume's working set. When the first volume shows
that that does not fit, the workers combine the coils if the device did, else the host queue serves
the run. A volume the device refuses is cut by the host chain with the same draws, and counted in
the stamp.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.device_backend import backend_for
from spectramr.data.batch_types import HOST_KEYS
from spectramr.data.plane import draws
from spectramr.data.plane.constants import LOCATION
from spectramr.data.plane.device_batch import PARTS, WORK
from spectramr.data.plane.device_checks import FinishedBatch, check_batch, take_status
from spectramr.data.plane.device_patches import corners_of, cut, host_visit, nbytes, own
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane.patch_schedule import Patch, PatchSchedule, Visit
from spectramr.data.plane.queue_bound import queue_bound
from spectramr.data.plane.samplers import UniformSampler

__all__ = ["DeviceQueue", "queue_refusal"]


def queue_refusal(queue: Any) -> str | None:
    """Why the visits of ``queue`` cannot run on the device, or None."""
    if type(queue.sampler) is not UniformSampler:
        return f"the {type(queue.sampler).__name__} patch sampler reads a voxel map"
    if queue.subject_sampler is not None:
        return "a custom subject sampler"
    return None


@dataclass(frozen=True)
class QueueWork:
    """One batch's patches and the visits to run for them, carried by the batch to the feed."""

    visits: DeviceQueue
    loader: Any
    fresh: list[tuple[Visit, list[int]]]
    patches: list[Patch]
    root: int

    @property
    def chain(self) -> Any:
        return self.visits.chain

    def finish(self, moved: Mapping[str, Any], host: Mapping[str, Any]) -> dict[str, Any]:
        return self.visits.finish(self, moved[PARTS], host[PARTS])


@dataclass(frozen=True)
class HostWork:
    """A finished batch of the host queue, once the queue has left the device."""

    chain: Any

    def finish(self, moved: Mapping[str, Any], host: Mapping[str, Any]) -> dict[str, Any]:
        [batch], [source] = moved[PARTS], host[PARTS]
        return {**batch, **{k: source[k] for k in HOST_KEYS & source.keys()}}


class DeviceQueue:
    """The visits of ``queue`` on the device of ``chain``; its position outlives a loader epoch."""

    def __init__(self, queue: Any, chain: Any, batch_size: int, ahead: int = 0) -> None:
        self.queue, self.chain, self.batch_size, self.ahead = queue, chain, batch_size, ahead
        #: Why the host queue serves the run, once it does.
        self.left: str | None = None
        self._position = 0  # patches popped since the stream's start
        self._checked = False
        self._reset()

    def _reset(self) -> None:
        self._schedule: PatchSchedule | None = None
        #: The loading passes, each with the number of its volumes not taken yet.
        self._live: dict[int, tuple[Any, int]] = {}
        self._held: dict[Patch, tuple[dict[str, Any], list[int]]] = {}
        #: The visits the device refused, and every host-made visit still in use.
        self._refused: dict[Visit, str] = {}
        self._made: dict[Visit, list[Any]] = {}

    @property
    def schedule(self) -> PatchSchedule:
        # Made at the first use, which comes after ``Queue.shard`` has named the rank.
        if self._schedule is None:
            schedule = PatchSchedule(self.queue)
            if self._position:
                schedule.advance(self._position)
            self._schedule = schedule
        return self._schedule

    def advance(self, patches: int) -> None:
        """Continue ``patches`` further on, as if they had been served."""
        if patches < 0:
            raise ValueError(f"cannot advance a patch stream by {patches}")
        self.close()
        self._position += int(patches)

    def close(self) -> None:
        """End the loading passes and free the patches held; a later pop continues the stream."""
        live = self._live
        self._reset()
        for one, _ in live.values():
            one.close()

    def leave_device(self, reason: str) -> None:
        """The host queue serves the stream from here on: the same patches from the same draws."""
        self.close()
        self.left = reason
        self.chain.leave_device(reason)
        if self._position:
            self.queue.advance_patches(self._position)

    def provenance(self) -> dict[str, int] | None:
        """The bound of what the device holds, from the queue's settings."""
        if self.left is not None:
            return None
        return queue_bound(self.queue, self.batch_size, self.ahead).stamp()

    def _open(self) -> None:
        """Start loading the next subject pass, in the order its volumes are first needed."""
        by_pass: dict[int, list[int]] = {}
        while not by_pass:
            for visit in self.schedule.upcoming():
                by_pass.setdefault(visit.pass_index, []).append(visit.subject)
        q = self.queue
        for pass_index, subjects in by_pass.items():
            loader = SubjectsLoader(
                self.chain.view,
                num_workers=q.num_workers,
                prefetch_factor=q.subject_prefetch,
                batch_size=1,
                collate_fn=self.chain.collate,
                sampler=subjects,
            )
            loader.draw_role = q.draw_role
            loader.set_epoch(pass_index)
            self._live[pass_index] = iter(loader), len(subjects)

    def batches(self, loader: Any, sizes: Sequence[int]) -> Iterator[dict]:
        """One raw batch per entry of ``sizes`` (its patch count): the volumes it first needs and
        the :class:`QueueWork` that cuts them and gathers its patches. The batches of the host
        queue of ``loader`` once it serves the run."""
        root = draws.loader_seed(self.queue.draw_role)
        if root is None:
            raise RuntimeError(
                "the device patch queue needs the run's SeedPlan (or a seeded draw_scope): its "
                "draws have no root"
            )
        for at, size in enumerate(sizes):
            if self.left is not None:
                yield from self._from_host(loader, sizes[at:], root)
                return
            fresh, patches, parts = [], [], []
            for _ in range(size):
                if not self._live:  # every volume of the pass is taken: read ahead
                    self._open()
                patch, wanted = self.schedule.pop()
                self._position += 1
                patches.append(patch)
                if wanted is not None:
                    fresh.append((patch.visit, wanted))
                    parts += self._take(patch.visit.pass_index)
            yield {PARTS: parts, WORK: QueueWork(self, loader, fresh, patches, root)}

    def _take(self, pass_index: int) -> list[dict[str, Any]]:
        """The next raw volume of ``pass_index``, as the one part of its batch; the pass ends, and
        its workers with it, at its last volume."""
        live, left = self._live.pop(pass_index)
        try:
            return next(live)
        finally:
            if left > 1:
                self._live[pass_index] = live, left - 1
            else:
                live.close()

    def _from_host(self, loader: Any, sizes: Sequence[int], root: int) -> Iterator[dict]:
        """The host queue's next batches, as ``iter(loader)`` makes them."""
        collate, slots = loader._host_collate()
        live = loader._item_pass(
            self.queue, collate, [list(range(n)) for n in sizes], 0, root, 0,
            pin=loader.pin_memory, slots=slots,
        )  # fmt: skip
        try:
            for batch in live:
                yield {PARTS: [batch], WORK: HostWork(self.chain)}
        finally:
            live.close()

    def finish(self, work: QueueWork, moved: list[Any], host: list[Any]) -> dict[str, Any]:
        """The device batch of ``work``: its fresh volumes run and cut, its patches gathered."""
        try:
            for at, (visit, wanted) in enumerate(work.fresh):
                raw, moved[at] = moved[at], None  # freed once the volume is cut
                misfit = self._cut(work, visit, wanted, raw, host[at])
                del raw
                if misfit is not None:
                    return self._leave_at(work, misfit)
            made = self._gathered(work)
        except BaseException:
            take_status(self.chain.device)  # dropped with the batch, not left for the next one
            raise
        if isinstance(made, str):
            take_status(self.chain.device)
            self.chain.refused_batch(made)
            made = self.chain.moved(self._host_made(work))
        for visit in {p.visit for p in work.patches}:
            if not self.schedule.waiting(visit):
                self._refused.pop(visit, None)
                self._made.pop(visit, None)
        return made

    def _cut(self, work: QueueWork, visit: Visit, wanted: list[int], raw: Any, host: Any) -> Any:
        """Run ``visit`` and hold its ``wanted`` patches. Returns why the device cannot hold the
        queue, asked once, of the first volume."""
        size = self.queue.sampler._size()
        try:
            volume = self.chain.transformed(
                raw, host, (work.root, visit.pass_index, [visit.subject])
            )
        except NotImplementedError as refusal:
            self._refused[visit] = str(refusal)
            return None
        corners = corners_of(self.queue.sampler, volume, visit, wanted, work.root)
        patches = cut(volume, corners, size)
        for index, corner, patch in zip(wanted, corners, patches, strict=True):
            box = [*corner, *(i + n for i, n in zip(corner, size, strict=True))]
            self._held[Patch(visit, index)] = patch, box
        if self._checked:
            return None
        self._checked = True
        backend, device = backend_for(self.chain.device), self.chain.device
        cached = backend.memory_reserved(device) - backend.memory_allocated(device)
        return queue_bound(self.queue, self.batch_size, self.ahead).misfit(
            free=backend.mem_get_info(device)[0] + cached,
            patch=nbytes(patches[0]),
            volume=nbytes(raw),
            cut=len(patches),
            copied=len(work.fresh),
        )

    def _gathered(self, work: QueueWork) -> FinishedBatch | str:
        """The batch of ``work``'s patches, or why the device refuses it."""
        chain, options = self.chain, self.chain.collate.options
        rows = [self._held.pop(patch, None) for patch in work.patches]
        for patch in work.patches:
            if patch.visit in self._refused:
                return self._refused[patch.visit]
        parts = [patch for patch, _ in rows]
        if len(parts) == 1:  # joining copies; one row would hand its volume's tensors on
            parts = [own(parts[0])]
        try:
            out = chain.collate.finish(parts)
        except NotImplementedError as refusal:
            return str(refusal)
        pin = backend_for(chain.device).pins_host_memory
        where = torch.tensor([box for _, box in rows], pin_memory=pin)
        out[LOCATION] = where.to(chain.device, non_blocking=True)
        names = [f"{p.visit.subject} (patch {p.index})" for p in work.patches]
        return FinishedBatch(
            out, check_batch(out, names, chain.device, values=options["validate_nans"])
        )

    def _host_made(self, work: QueueWork) -> dict[str, Any]:
        """The host queue's batch of ``work``'s patches; each visit is run once and kept while a
        later batch needs it."""
        for visit, _ in work.patches:
            if visit not in self._made:
                self._made[visit] = host_visit(self.queue, visit)
        return work.loader.collate_fn([self._made[v][k] for v, k in work.patches])

    def _leave_at(self, work: QueueWork, reason: str) -> dict[str, Any]:
        """Take less of the device before ``work``, the stream's first batch, was served; its batch."""
        self._position -= len(work.patches)
        take_status(self.chain.device)
        if (combined := self.chain.combined) is not None:
            self.close()
            combined.keep_head_on_host(reason)
            self.chain = work.loader.device_chain = combined
            self._checked = False
            [raw] = self.batches(work.loader, [len(work.patches)])
            return raw[WORK].finish(combined.moved(raw, frozenset({WORK})), raw)
        self.leave_device(reason)
        [raw] = self._from_host(work.loader, [len(work.patches)], work.root)
        return self.chain.moved(raw[PARTS][0])
