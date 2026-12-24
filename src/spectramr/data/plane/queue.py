"""``Queue``: torchio's patch queue, its subjects loaded by the plane loader's worker threads.

The bookkeeping is torchio's, run by ``native.PlaneQueue``: fills of up to ``max_length`` patches,
a subject cut by a full queue carried into the next fill, the shuffle, ``reverse`` then ``pop``.
The draws are the plane's, each in its own scope so none depends on threads or ``max_length``:

- subject pass ``p``: the order is the loader's (a permutation keyed by ``p`` when shuffled), and
  subject ``i`` is loaded and transformed in ``draw_scope(i, pass_index=p)``;
- on the same worker thread, the visit's patches are drawn in ``draw_scope("patch:i",
  pass_index=p)``, patch ``k`` being the subject's ``k``-th sampler draw; a visit cut by a full
  queue carries its remaining patches into the next fill;
- fill ``f`` shuffles in ``draw_scope("queue.shuffle", pass_index=f)``.

A visit runs on the loader's item path (``plane_item_pass``'s ``visit``): after the subject's
item, the draws and the crops run without the GIL, which is taken to hand the chain back, for
the sampler's checks, to build a weighted sampler's map and to wrap the patches. The sampler is
a ``UniformSampler``, ``WeightedSampler`` or ``LabelSampler`` (exactly: a subclass is refused).
Seeds come from the active scope (else the installed ``SeedPlan``): a subject pass and its
patches take the seed active when the pass starts (at construction with
``start_background=True``), the shuffle takes the seed active at each fill. ``pass_index`` and
``fill_index`` give the position of the stream. A queue given ``draw_role`` folds the role into
that seed, as its loaders do (``draws.loader_seed``). Peak memory: ``max_length`` patches, the
carried remainder of one visit, and the subject loader's window (``num_workers * subject_prefetch``
visits of ``samples_per_volume`` patches each, plus each worker's own subject). With no workers
``subject_prefetch`` is ``None``, else the value set, or torch's default 2.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Sequence, Sized
from typing import Any, Protocol

from torch.utils.data import Dataset, Sampler

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.loader import SubjectsLoader, subject_order
from spectramr.data.plane.queue_provenance import queue_provenance
from spectramr.data.plane.samplers import PatchSampler
from spectramr.data.plane.shard import EpochShare, check_queue_share
from spectramr.data.plane.slice_maps import SliceMaps
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.weighted_samplers import require_stock_sampler
from spectramr.data.stage_common import volume_ops as ops
from spectramr.data.stage_common.volume_ops import NUM_SAMPLES

_first = operator.itemgetter(0)


class QueueSubjects(Protocol):
    """A map-style dataset that lists its subjects without loading them."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int, /) -> Any: ...
    def dry_iter(self) -> Sequence[Any]: ...


class Queue(Dataset):
    _plane_pops_patches = True
    #: Subjects in flight per worker (torchio's signature has no slot): set before the first pass.
    subject_prefetch: int | None = None
    #: Where the patches' ESPIRiT maps are estimated (``slice_maps``): set before the first pass.
    slice_maps: SliceMaps | None = None
    #: The device's route over these subjects (``device_queue``); popping the queue stays the host's.
    device_visits: Any = None
    _plane_draw_role: str | None = None
    _reopen_at: int | None = None  #: subjects taken from the pass ``close`` ended
    share: EpochShare | None = None  #: a rank's share of every subject pass, set by ``shard``
    get_max_memory = ops.get_max_memory
    get_max_memory_pretty = ops.get_max_memory_pretty
    __repr__ = ops.queue_repr

    def __init__(
        self,
        subjects_dataset: QueueSubjects,
        max_length: int,
        samples_per_volume: int,
        sampler: PatchSampler,
        subject_sampler: Sampler | None = None,
        num_workers: int = 0,
        shuffle_subjects: bool = True,
        shuffle_patches: bool = True,
        start_background: bool = True,
        verbose: bool = False,
    ):
        self.subjects_dataset = subjects_dataset
        self.max_length = max_length
        self.shuffle_subjects = shuffle_subjects
        self.shuffle_patches = shuffle_patches
        self.samples_per_volume = samples_per_volume
        self.sampler = sampler
        self.subject_sampler = subject_sampler
        self.num_workers = num_workers
        self.verbose = verbose
        self.start_background = start_background
        self._subjects_iterable = None
        self._core = native.PlaneQueue()
        self.pass_index = -1
        self._served = 0
        require_stock_sampler(sampler)
        if self.shuffle_subjects and self.subject_sampler is not None:
            raise ValueError(
                "The flag shuffle_subjects cannot be set when a subject sampler is passed"
            )
        if start_background:
            self._initialize_subjects_iterable()

    @property
    def draw_role(self) -> str | None:
        """The loader role folded into the draws (torchio's signature has no slot)."""
        return self._plane_draw_role

    @draw_role.setter
    def draw_role(self, role: str | None) -> None:
        if self._subjects_iterable is not None or self.pass_index >= 0:
            raise RuntimeError("set Queue.draw_role before its first subject pass starts")
        self._plane_draw_role = draws.check_role(role)

    def shard(self, share: EpochShare) -> None:
        """Serve only ``share``'s subjects of every pass. A pass already loading restarts."""
        counts = {self._get_subject_num_samples(s) for s in self.subjects_dataset.dry_iter()}
        fresh = not self._served and self.share is None and self.subject_sampler is None
        check_queue_share(share, counts, fresh=fresh)
        started = self._subjects_iterable is not None
        self._close_subjects_iterable()
        self.share, self.pass_index, self._core = share, -1, native.PlaneQueue()
        if started:
            self._initialize_subjects_iterable()

    def provenance_counts(self) -> dict[str, Any]:
        """The hook ``provenance.describe_dataloader`` records on the run."""
        return queue_provenance(self)

    def __len__(self) -> int:
        return self.iterations_per_epoch

    def __getitem__(self, index):
        self._served += 1
        return self._core.pop(
            self._get_next_visit, self.num_subjects, draws.loader_seed(self.draw_role),
            self.max_length, self.shuffle_patches,
        )  # fmt: skip

    @property
    def patches_list(self) -> list[Subject]:
        return self._core.patches_list

    @property
    def fill_index(self) -> int:
        return self._core.fill_index

    @property
    def _num_sampled_subjects(self) -> int:
        return self._core.sampled

    def __iter__(self):
        raise TypeError(
            "Queue is popped by a loader: iterate SubjectsLoader(queue, num_workers=0), not the queue"
        )

    def __del__(self):
        self._close_subjects_iterable()

    def _initialize_subjects_iterable(self):
        self._close_subjects_iterable()
        self._subjects_iterable = self._get_subjects_iterable()

    def _close_subjects_iterable(self) -> None:
        iterator = getattr(self, "_subjects_iterable", None)
        self._subjects_iterable = self._reopen_at = None
        if iterator is not None:
            iterator.close()

    def close(self) -> None:
        """End the loading pass and its workers; a later pop goes on where the stream stood."""
        at = self._reopen_at if self._subjects_iterable is None else self._num_sampled_subjects
        self._close_subjects_iterable()
        self._reopen_at = at
        if self.device_visits is not None:
            self.device_visits.close()

    @property
    def subjects_iterable(self):
        if self._subjects_iterable is None:
            at, self._reopen_at = self._reopen_at, None
            self.pass_index -= at is not None
            self._subjects_iterable = self._get_subjects_iterable(start=at or 0)
        return self._subjects_iterable

    @property
    def num_subjects(self) -> int:
        if self.subject_sampler is None:
            whole = len(self.subjects_dataset)
            return whole if self.share is None else self.share.size(whole)
        if not isinstance(self.subject_sampler, Sized):
            raise ValueError("The subject sampler passed to the queue must have a __len__ method")
        return len(self.subject_sampler)

    @property
    def num_patches(self) -> int:
        return len(self._core)

    @property
    def iterations_per_epoch(self) -> int:
        subjects = self.subjects_dataset.dry_iter()
        if self.share is not None:  # every subject gives the same count (``shard``)
            return self.num_subjects * self._get_subject_num_samples(subjects[0])
        if self.subject_sampler is not None:
            subjects = [subjects[i] for i in self.subject_sampler]
        return sum(self._get_subject_num_samples(subject) for subject in subjects)

    def advance_patches(self, patches: int) -> None:
        """Continue the stream ``patches`` further on, as if they had been served.

        ``queue_stream.locate`` finds the fill holding the target from the per-subject patch
        counts; that pass restarts at its position, the visit cut by the last full queue is
        redrawn for its carried patches, and the fill's served patches are popped. Every draw is
        keyed by (seed, pass, subject) or (seed, fill), so the rest of the stream is the same.
        """
        if self.device_visits is not None and self.device_visits.left is None:
            return self.device_visits.advance(patches)
        from spectramr.data.plane.queue_stream import locate
        from spectramr.data.plane_spec.errors import PlaneRefused

        if patches < 0:
            raise ValueError(f"cannot advance a patch stream by {patches}")
        if self.subject_sampler is not None:
            raise PlaneRefused(
                "loader", "queue", "subject_sampler", "a custom subject sampler cannot skip"
            )
        target, seed = self._served + int(patches), draws.loader_seed(self.draw_role)
        counts = [self._get_subject_num_samples(s) for s in self.subjects_dataset.dry_iter()]
        order_of = functools.partial(self._pass_order, seed=seed)
        start = locate(
            target, max_length=self.max_length, num_subjects=self.num_subjects, counts=counts,
            order_of=order_of,
        )  # fmt: skip
        self._close_subjects_iterable()
        carry: list[Subject] = []
        if start.carry:
            cut = order_of(start.pass_index)[start.position - 1]
            visit = iter(self._subject_loader(start.pass_index, sampler=[cut]))
            carry = next(visit)[-start.carry :]
            visit.close()
        self._core = native.PlaneQueue()
        sampled = start.position if start.pass_index >= 0 else 0
        self._core.__setstate__(([], carry, sampled, start.pass_index, start.fill))
        self.pass_index = start.pass_index
        if start.pass_index >= 0 and start.position < self.num_subjects:
            self.pass_index -= 1
            self._subjects_iterable = self._get_subjects_iterable(start=start.position)
        for _ in range(start.skip):
            self[0]
        self._served = target

    def _pass_order(self, pass_index: int, seed: int | None) -> list[int]:
        """The dataset indices of subject pass ``pass_index``, as its loader draws them."""
        order = subject_order(self.subjects_dataset, self.shuffle_subjects, pass_index, seed)
        return order if self.share is None else self.share.select(order)

    def _get_subject_num_samples(self, subject) -> int:
        return getattr(subject, NUM_SAMPLES, self.samples_per_volume)

    def _get_next_visit(self) -> tuple[list[Subject], int]:
        try:
            return next(self.subjects_iterable), self.pass_index
        except StopIteration:
            self._initialize_subjects_iterable()
            return next(self.subjects_iterable), self.pass_index

    def _subject_loader(self, pass_index: int, sampler=None) -> SubjectsLoader:
        """The loader of subject pass ``pass_index`` (only ``sampler``'s subjects when given)."""
        dataset, collate, maps = self.subjects_dataset, _first, self.slice_maps
        if maps is not None and maps.stage is not None:
            dataset, collate = maps.view, maps.collate
        loader = SubjectsLoader(
            dataset,
            num_workers=self.num_workers,
            prefetch_factor=self.subject_prefetch,
            batch_size=1,
            collate_fn=collate,
            sampler=self.subject_sampler if sampler is None else sampler,
            shuffle=self.shuffle_subjects and sampler is None,
        )
        if self.share is not None and sampler is None:
            loader = loader.sharded(self.share.rank, self.share.world, pad=self.share.pad)
        loader.draw_role = self.draw_role
        loader._plane_pass = pass_index
        loader._plane_visit = (self.sampler, self.samples_per_volume, self.max_length)
        return loader

    def _get_subjects_iterable(self, start: int = 0):
        self.pass_index += 1
        loader = self._subject_loader(self.pass_index)
        if start:
            loader.sampler.skip_next_epoch(start)
        return iter(loader)
