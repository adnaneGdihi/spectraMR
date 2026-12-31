"""DDP loader rewrap helper (data-builders SSOT for DataLoader construction).

Consumed: :func:`wrap_with_distributed_sampler` (``infrastructure/distributed``) and
:func:`notify_epoch` (``pipelines/training_loop.py``).
"""

import sys
from collections.abc import Sized
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover — annotation-only import
    import torch


def wrap_with_distributed_sampler(
    loader: "torch.utils.data.DataLoader",
    *,
    shuffle: bool = False,
    num_replicas: int | None = None,
    rank: int | None = None,
    seed: int,
    evaluation: bool = False,
) -> "torch.utils.data.DataLoader":
    """Give ``loader`` a data-parallel shard, and return the loader that now serves it.

    A plane ``SubjectsLoader`` splits its own order (``SubjectsLoader.sharded``). A plane
    ``Queue`` behind a plain loader is refused: it ignores the sampler index.

    PyTorch does not expose a public way to swap a sampler on an
    existing ``DataLoader``, so the loader is reconstructed. This helper lives
    in the data-builders subtree (CLAUDE.md pitfall #11) so pipelines code can
    wrap loaders for DDP without instantiating ``DataLoader`` directly.

    Args:
        loader: The non-distributed loader to rewrap.
        shuffle: Whether the distributed sampler should shuffle.
        num_replicas: Data-parallel group size. ``None`` means the world size.
        rank: This rank's index in the data-parallel group. ``None`` means the global rank.
        seed: Base seed of the shuffle; the epoch is mixed in by :func:`notify_epoch`.
        evaluation: Score each sample exactly once (:class:`ShardedEvalSampler`, no
            padding). Requires ``shuffle=False``. Validation and test loaders pass True.

    Returns:
        A new ``DataLoader`` with a ``DistributedSampler`` attached that preserves the source loader's batch
        size, workers, pin-memory, drop-last, collate, worker-init, and
        persistent-workers settings.
    """
    import logging

    from torch.utils.data import DataLoader as _DataLoader
    from torch.utils.data import RandomSampler, SequentialSampler

    # A plane loader implies the import.
    mixed = sys.modules.get("spectramr.data.plane.mixed_loader")
    plane = sys.modules.get("spectramr.data.plane.loader")
    plane_queue = sys.modules.get("spectramr.data.plane.queue")
    if (plane is not None and isinstance(loader, plane.SubjectsLoader)) or (
        mixed is not None and isinstance(loader, mixed.MixedLoader)
    ):
        import torch.distributed as dist

        # Its own order is split, so ``shuffle`` and ``seed`` are not read: N ranks serve the
        # epoch one rank would.
        return loader.sharded(
            dist.get_rank() if rank is None else rank,
            dist.get_world_size() if num_replicas is None else num_replicas,
            pad=not evaluation,
        )
    if plane_queue is not None and isinstance(loader.dataset, plane_queue.Queue):
        raise ValueError(
            f"wrap_with_distributed_sampler cannot shard a plain {type(loader.dataset).__name__}: "
            "it ignores the sampler index, so every rank would draw the full subject set."
        )

    if evaluation and shuffle:
        raise ValueError(
            "wrap_with_distributed_sampler(evaluation=True) shards in dataset order: "
            "shuffle must be False."
        )
    if loader.batch_size is None:
        raise ValueError(
            "wrap_with_distributed_sampler cannot rewrap a loader built with a custom "
            "batch_sampler (batch_size is None): rebuilding it with a DistributedSampler "
            "would drop the batching rule. Shard the batch_sampler instead."
        )
    from spectramr.data import resumable_sampler
    from spectramr.data.group_sampler import GroupBalancedSampler
    from spectramr.data.resumable_sampler import SkipOnceMixin
    from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler

    if evaluation:
        import torch.distributed as dist

        from spectramr.data.eval_sampler import ShardedEvalSampler

        world = dist.get_world_size() if num_replicas is None else num_replicas
        index = dist.get_rank() if rank is None else rank
        if not isinstance(loader.dataset, Sized):
            raise ValueError(
                f"wrap_with_distributed_sampler(evaluation=True) needs a sized dataset, got "
                f"{type(loader.dataset).__name__}."
            )
        sampler = ShardedEvalSampler(len(loader.dataset), rank=index, num_replicas=world)
    elif isinstance(loader.sampler, VolumeBlockedSliceSampler):
        # Keep the volume-blocked order: it is what makes slice-expanded volumes
        # affordable (~240x fewer decodes than a plain shuffle). Each rank gets a
        # static share of the containers, so a volume is decoded on one rank rather
        # than on every rank.
        import torch.distributed as dist

        world = dist.get_world_size() if num_replicas is None else num_replicas
        index = dist.get_rank() if rank is None else rank
        sampler = loader.sampler.sharded(index, world)
    elif isinstance(loader.sampler, GroupBalancedSampler):
        # Keep the group-balanced draw: every rank draws the same order and keeps its stride.
        import torch.distributed as dist

        world = dist.get_world_size() if num_replicas is None else num_replicas
        index = dist.get_rank() if rank is None else rank
        sampler = loader.sampler.sharded(index, world)
    else:
        if not isinstance(loader.sampler, (RandomSampler, SequentialSampler, SkipOnceMixin)):
            logging.getLogger(__name__).warning(
                "[DDP] replacing the loader's %s with a DistributedSampler; its ordering "
                "is not preserved across ranks.",
                type(loader.sampler).__name__,
            )
        # Only the explicit overrides are passed: the defaults read the world group.
        extra = {k: v for k, v in (("num_replicas", num_replicas), ("rank", rank)) if v is not None}
        sampler = resumable_sampler.ResumableDistributedSampler(
            loader.dataset, shuffle=shuffle, seed=seed, **extra
        )
    return _DataLoader(
        dataset=loader.dataset,
        batch_size=loader.batch_size,
        sampler=sampler,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=loader.drop_last,
        collate_fn=loader.collate_fn,
        worker_init_fn=loader.worker_init_fn,
        # Preserve the source loader's prefetch depth; without this the rewrap
        # silently reverts to PyTorch's default (2). prefetch_factor must be
        # None when there are no workers.
        prefetch_factor=(loader.prefetch_factor if loader.num_workers > 0 else None),
        persistent_workers=(loader.persistent_workers if loader.num_workers > 0 else False),
        generator=loader.generator,
        timeout=loader.timeout,
        multiprocessing_context=loader.multiprocessing_context,
        pin_memory_device=loader.pin_memory_device,
    )


def notify_epoch(loader: "torch.utils.data.DataLoader", epoch: int) -> None:
    """Tell the loader, its sampler and its dataset which epoch it is in, where they take one."""
    for owner in (loader, loader.sampler, loader.dataset):
        set_epoch = getattr(owner, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)
