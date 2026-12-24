"""``SubjectsDataset`` and ``SubjectsLoader``: torchio's batch layout served by worker threads.

``num_workers`` is a thread count (0: the calling thread). Each pass is a native
``plane_item_pass``: threads claim batches in index order and hand batches back in index order.
With a stock dataset, subject lift and the transform (one stage chain) run without the GIL,
which is taken only to view each subject's tensors and for Python steps of the chain; any other
dataset's item is ``dataset[i]``, run with the GIL. The default collate stacks in Rust; any other
``collate_fn`` is called on the items. Each sample runs inside
``draw_scope(index, pass_index=pass, role=draw_role)`` with the caller's scope seed (else the
installed ``SeedPlan``), so a pass is a function of (seed, pass) and not of the thread count; a
loader given ``draw_role`` folds its role into that seed (``draws.loader_seed``).
The pass is the epoch ``notify_epoch`` hands ``set_epoch``, else one more than the last; a resume
skips a pass's first samples at sampler level (``SkipOnceMixin``), so the rest are the same draws.
Shuffling is a Philox permutation keyed by the pass; ``sharded`` serves one data-parallel rank's
share of it. A failing sample ends the pass after every
earlier batch and raises its own exception once, with a note naming the sample and the stage.

Threads only: there is no forked worker. A process forked during a pass gets none of its
threads, and resuming that pass in the child raises; a new ``iter(loader)`` there starts fresh.
``pin_memory=True`` lands each batch in page-locked memory inside the pass, on its worker thread:
the native collate writes one pinned slab per batch, a ``collate_fn`` with a ``layout`` writes its
tensors straight into that slab (``out_slots``), and any other ``collate_fn``'s batch is packed into
one (``spectramr_io.pin_batch``); keys that alias one storage stay one buffer. Slabs are recycled by
torch's pinned allocator only: a block returns to it when the batch's last tensor is freed, and is
handed out again once the device copies recorded on it are done, so no live batch is rewritten.
Every other DataLoader option the plane does not implement raises instead of being ignored.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler

from spectramr.core.worker_affinity import active_worker_cpus
from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.open_passes import track_pass
from spectramr.data.plane.shard import EpochShare, ShardedOrder
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.prefetch_policy import TORCH_DEFAULT_PREFETCH
from spectramr.data.resumable_sampler import ResumableSequentialSampler, SkipOnceMixin
from spectramr.data.staging import background as staging_background

if TYPE_CHECKING:
    from spectramr.data.plane.queue import Queue

__all__ = ["SubjectsDataset", "SubjectsLoader"]

#: DataLoader options with no plane implementation, and the default that is accepted.
_REFUSED = {
    "timeout": 0,
    "worker_init_fn": None,
    "multiprocessing_context": None,
    "generator": None,
    "persistent_workers": False,
    "pin_memory_device": "",
    "in_order": True,
}


class SubjectsDataset(Dataset):
    def __init__(
        self,
        subjects: Sequence[Subject],
        transform: Callable[[Subject], Subject] | None = None,
        load_getitem: bool = True,
    ):
        self._parse_subjects_list(subjects)
        self._subjects = subjects
        self.set_transform(transform)
        self.load_getitem = load_getitem

    def __len__(self) -> int:
        return len(self._subjects)

    def __getitem__(self, index: int) -> Subject:
        try:
            index = int(index)
        except (RuntimeError, TypeError) as err:
            raise ValueError(
                f'Index "{index}" must be int or compatible dtype, '
                f'but an object of type "{type(index)}" was passed'
            ) from err
        subject = copy.deepcopy(self._subjects[index])
        if self.load_getitem:
            subject.load()
        if self._transform is not None:
            subject = self._transform(subject)
        return subject

    def dry_iter(self) -> Sequence[Subject]:
        return self._subjects

    def set_transform(self, transform: Callable[[Subject], Subject] | None) -> None:
        if transform is not None and not callable(transform):
            raise ValueError(
                f"The transform must be a callable object, but it has type {type(transform)}"
            )
        self._transform = transform

    @staticmethod
    def _parse_subjects_list(subjects_list: Iterable[Subject]) -> None:
        try:
            iter(subjects_list)
        except TypeError as e:
            raise TypeError(f"Subject list must be an iterable, not {type(subjects_list)}") from e
        if not subjects_list:
            raise ValueError("Subjects list is empty")
        for subject in subjects_list:
            if not isinstance(subject, Subject):
                raise TypeError(
                    f'Subjects list must contain instances of Subject, not "{type(subject)}"'
                )


class _PhiloxShuffle(SkipOnceMixin, Sampler[int]):
    """Every index once per pass, in a permutation keyed by (seed, pass)."""

    def __init__(self, data_source) -> None:
        self.data_source = data_source
        self.pass_index, self.seed = 0, None

    def __len__(self) -> int:
        return len(self.data_source)

    def __iter__(self):
        with draws.draw_scope("loader.order", pass_index=self.pass_index, seed=self.seed):
            order = draws.permutation("SubjectsLoader.shuffle", None, len(self.data_source))
        return self._skipped(iter(order))


def subject_order(dataset, shuffle: bool, pass_index: int, seed: int | None) -> list[int]:
    """Every dataset index in the order subject pass ``pass_index`` visits it."""
    if not shuffle:
        return list(range(len(dataset)))
    order = _PhiloxShuffle(dataset)
    order.pass_index, order.seed = pass_index, seed
    return list(order)


#: The orders that cover the whole dataset, which a rank may take its share of.
_WHOLE_ORDERS = (_PhiloxShuffle, ResumableSequentialSampler)


def _collate(subjects: list[Subject]) -> dict[str, Any]:
    return native.plane_collate(subjects)


class SubjectsLoader(DataLoader):
    _collate = staticmethod(_collate)

    #: The ``DeviceChain`` of a loader whose transforms run on the run device (``device_chain.py``).
    device_chain: Any = None

    #: The loader role folded into the draws (torchio's signature has no slot): set before iter.
    _plane_draw_role: str | None = None

    @property
    def draw_role(self) -> str | None:
        return self._plane_draw_role

    @draw_role.setter
    def draw_role(self, role: str | None) -> None:
        self._plane_draw_role = draws.check_role(role)

    def __init__(self, dataset, collate_fn=None, **kwargs):
        for key, default in _REFUSED.items():
            if key in kwargs and kwargs.pop(key) != default:
                raise NotImplementedError(
                    f"SubjectsLoader({key}=...) is not implemented by spectramr.data.plane "
                    f"(its workers are threads of one process); only {default!r} is accepted"
                )
        workers = int(kwargs.pop("num_workers", 0))
        prefetch = kwargs.pop("prefetch_factor", None)
        if workers < 0 or (prefetch is not None and (workers == 0 or prefetch < 1)):
            raise ValueError(
                f"num_workers={workers}, prefetch_factor={prefetch}: workers must be >= 0, and a "
                "prefetch factor (>= 1) needs workers"
            )
        if kwargs.get("batch_size", 1) is None or isinstance(dataset, IterableDataset):
            raise NotImplementedError(
                "SubjectsLoader serves map-style datasets in batches; batch_size=None and "
                "iterable datasets are not implemented"
            )
        pin = bool(kwargs.pop("pin_memory", False))
        if kwargs.pop("shuffle", False):
            if kwargs.get("sampler") is not None or kwargs.get("batch_sampler") is not None:
                raise ValueError("sampler option is mutually exclusive with shuffle")
            kwargs["sampler"] = _PhiloxShuffle(dataset)
        elif kwargs.get("sampler") is None and kwargs.get("batch_sampler") is None:
            kwargs["sampler"] = ResumableSequentialSampler(dataset)
        collate_fn = collate_fn or _collate
        super().__init__(dataset=dataset, collate_fn=collate_fn, **kwargs)
        self.num_workers, self.pin_memory = workers, pin
        self.prefetch_factor = TORCH_DEFAULT_PREFETCH if prefetch is None and workers else prefetch
        self._plane_pass = 0
        self._plane_batches: list[list[int]] = []
        self._plane_visit = None

    def set_epoch(self, epoch: int) -> None:
        """The pass the next ``iter`` serves (``notify_epoch``: the training loop's epoch)."""
        self._plane_pass = int(epoch)

    def sharded(self, rank: int, world: int, *, pad: bool) -> SubjectsLoader:
        """The loader of data-parallel rank ``rank`` of ``world``: its ``EpochShare`` of this
        loader's order. A patch queue is sharded in place, over its subjects."""
        share = EpochShare(rank, world, pad)
        if getattr(self.dataset, "_plane_pops_patches", False):
            cast("Queue", self.dataset).shard(share)
            loader = self
        elif self.batch_size is None or type(self.sampler) not in _WHOLE_ORDERS:
            raise ValueError(
                f"cannot shard a SubjectsLoader ordered by {type(self.sampler).__name__}: only "
                "its own shuffled or sequential order is split, and only once"
            )
        else:
            loader = SubjectsLoader(
                self.dataset,
                collate_fn=self.collate_fn,
                batch_size=self.batch_size,
                sampler=ShardedOrder(cast("Sampler[int]", self.sampler), share),
                num_workers=self.num_workers,
                prefetch_factor=self.prefetch_factor,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
            )
            loader.draw_role = self.draw_role
            loader.device_chain = self.device_chain
            loader._plane_pass, loader._plane_visit = self._plane_pass, self._plane_visit
        if pad and len(loader) == 0:
            raise ValueError(
                f"rank {rank} of {world} would train on no batch: its share of the epoch is "
                f"smaller than batch_size={self.batch_size}. Use fewer ranks or a smaller batch."
            )
        return loader

    def _host_collate(self) -> tuple[Any, bool]:
        """The collate of a host batch, and whether it writes into the pass's pinned slab."""
        collate = None if self.collate_fn is _collate else self.collate_fn
        return collate, self.pin_memory and callable(getattr(collate, "layout", None))

    def __iter__(self):
        collate, slots = self._host_collate()
        return self._open_pass(self.dataset, collate, pin=self.pin_memory, slots=slots)[0]

    def device_pass(self) -> Any:
        """The next pass as raw batches for ``device_chain``, which draws as ``iter`` would."""
        from spectramr.data.plane.device_chain import RawPass

        chain, visits = self.device_chain, getattr(self.dataset, "device_visits", None)
        if visits is not None:
            return visits.batches(self, [len(b) for b in self._index_sampler])
        # The collate page-locks its own slab, so the pass pins nothing.
        live, pass_index, seed = self._open_pass(chain.view, chain.collate, pin=False, slots=False)
        if seed is None:
            live.close()
            raise RuntimeError(
                "the device transform chain needs the run's SeedPlan (or a seeded draw_scope): "
                "its draws have no root"
            )
        return RawPass(live, self, self._plane_batches, (seed, pass_index))

    def _open_pass(self, dataset: Any, collate: Any, *, pin: bool, slots: bool) -> tuple:
        """``(pass, pass index, draw root)`` of the next pass over ``dataset``."""
        pass_index, seed = self._plane_pass, draws.loader_seed(self.draw_role)
        self._plane_pass += 1
        order = self.sampler.base if isinstance(self.sampler, ShardedOrder) else self.sampler
        if isinstance(order, _PhiloxShuffle):
            order.pass_index, order.seed = pass_index, seed
        if self.num_workers and getattr(self.dataset, "_plane_pops_patches", False):
            raise RuntimeError("The loader that pops patches from the queue must use num_workers=0")
        batches = [list(map(int, b)) for b in self._index_sampler]
        self._plane_batches = batches
        staging_background.note_pass(dataset, batches)
        live = self._item_pass(
            dataset, collate, batches, pass_index, seed, self.num_workers, pin=pin, slots=slots
        )
        return live, pass_index, seed

    def _item_pass(
        self, dataset: Any, collate: Any, batches: list[list[int]], pass_index: int, seed: Any,
        workers: int, *, pin: bool, slots: bool,
    ) -> Any:  # fmt: skip
        window = workers * (self.prefetch_factor or 1)
        stock = (
            isinstance(dataset, SubjectsDataset)
            and type(dataset).__getitem__ is SubjectsDataset.__getitem__
        )
        # The calling thread is never rebound, so a pass without threads takes no CPU set.
        cpus = (list(active_worker_cpus()) or None) if workers else None
        live = native.plane_item_pass(
            dataset, stock, batches, pass_index, seed, self.draw_role, workers, window,
            collate, self._plane_visit, pin=pin, cpus=cpus, out_slots=slots,
        )  # fmt: skip
        return track_pass(live)
