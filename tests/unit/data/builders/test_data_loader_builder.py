"""Unit tests for ``spectramr.data.builders.data_loader_builder``.

Focuses on ``wrap_with_distributed_sampler`` — the DDP rewrap helper that must
faithfully carry over the source loader's settings (CLAUDE.md pitfall #11 keeps
DataLoader construction inside the data-builders subtree).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, Sampler, TensorDataset

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.data_loader_builder import notify_epoch, wrap_with_distributed_sampler


class _SequentialFakeSampler(Sampler):
    """A real ``Sampler`` so ``DataLoader`` accepts it without a process group."""

    def __init__(self, dataset) -> None:
        self._n = len(dataset)

    def __iter__(self):
        return iter(range(self._n))

    def __len__(self) -> int:
        return self._n


def _patched_distributed_sampler(dataset):
    """Stub the rewrap's distributed sampler to avoid initializing a process group."""
    return patch(
        "spectramr.data.resumable_sampler.ResumableDistributedSampler",
        lambda ds, shuffle=False, seed=0: _SequentialFakeSampler(ds),
    )


def test_distributed_rewrap_preserves_prefetch_factor() -> None:
    """The rewrapped DDP loader must keep the source loader's prefetch_factor.

    Regression: ``prefetch_factor`` was not forwarded, so a loader tuned with
    ``prefetch_factor=4`` silently fell back to the default (2) under DDP.
    """
    dataset = TensorDataset(torch.zeros(8, 2))
    loader = DataLoader(dataset, batch_size=2, num_workers=2, prefetch_factor=4)

    with _patched_distributed_sampler(dataset):
        rewrapped = wrap_with_distributed_sampler(loader, seed=0)

    assert rewrapped.prefetch_factor == 4


def test_distributed_rewrap_preserves_core_settings() -> None:
    """Batch size, workers, pin-memory and drop-last carry across the rewrap."""
    dataset = TensorDataset(torch.zeros(8, 2))
    loader = DataLoader(
        dataset, batch_size=4, num_workers=2, drop_last=True, pin_memory=False
    )

    with _patched_distributed_sampler(dataset):
        rewrapped = wrap_with_distributed_sampler(loader, seed=0)

    assert rewrapped.batch_size == 4
    assert rewrapped.num_workers == 2
    assert rewrapped.drop_last is True


# ── Dead-code prune pin (2026-06 data-pipeline audit) ──────────────────
# The duplicate ``DataLoaderBuilder`` / ``DataLoaderBuildConfig`` /
# ``build_data_loaders`` trio had ZERO production callers (the live
# train/val loader path is ``infrastructure/training/builders/DataBuilder``
# + ``DataPipelineDirector``).
# Only ``wrap_with_distributed_sampler`` is consumed (pipelines/parallel.py).
# These tests pin the deletion so the dead surface cannot silently return.


def test_dead_loader_trio_removed_from_module() -> None:
    import spectramr.data.builders.data_loader_builder as mod

    for name in ("DataLoaderBuilder", "DataLoaderBuildConfig", "build_data_loaders"):
        assert not hasattr(mod, name), (
            f"dead symbol {name!r} re-introduced in data_loader_builder — the "
            "live loader path is infrastructure/training/builders/DataBuilder"
        )


def test_dead_loader_trio_removed_from_package_exports() -> None:
    import spectramr.data.builders as pkg

    for name in ("DataLoaderBuilder", "DataLoaderBuildConfig"):
        assert name not in pkg.__all__
        assert not hasattr(pkg, name)


def test_wrap_with_distributed_sampler_still_importable() -> None:
    from spectramr.data.builders.data_loader_builder import (
        wrap_with_distributed_sampler as fn,
    )

    assert callable(fn)


def test_distributed_rewrap_preserves_generator_and_timeout() -> None:
    """These were dropped by the rewrap, so DDP quietly changed the loader."""
    dataset = TensorDataset(torch.zeros(8, 2))
    generator = torch.Generator().manual_seed(7)
    loader = DataLoader(
        dataset, batch_size=2, num_workers=2, timeout=30, generator=generator, pin_memory=False
    )

    with _patched_distributed_sampler(dataset):
        rewrapped = wrap_with_distributed_sampler(loader, seed=0)

    assert rewrapped.generator is generator
    assert rewrapped.timeout == 30


def test_distributed_rewrap_refuses_a_custom_batch_sampler() -> None:
    """A batch_sampler loader has batch_size None; rebuilding it would drop the batching rule."""
    import pytest
    from torch.utils.data import BatchSampler, SequentialSampler

    dataset = TensorDataset(torch.zeros(8, 2))
    loader = DataLoader(dataset, batch_sampler=BatchSampler(SequentialSampler(dataset), 2, False))

    with pytest.raises(ValueError, match="batch_sampler"):
        wrap_with_distributed_sampler(loader, seed=0)


def test_distributed_rewrap_says_when_it_replaces_a_custom_sampler(caplog) -> None:
    """The volume-blocked slice order is lost under DDP; that must not be silent."""
    dataset = TensorDataset(torch.zeros(8, 2))
    loader = DataLoader(dataset, batch_size=2, sampler=_SequentialFakeSampler(dataset))

    with _patched_distributed_sampler(dataset), caplog.at_level("WARNING"):
        wrap_with_distributed_sampler(loader, seed=0)

    assert "_SequentialFakeSampler" in caplog.text


def test_distributed_rewrap_keeps_quiet_for_the_default_samplers(caplog) -> None:
    dataset = TensorDataset(torch.zeros(8, 2))
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    with _patched_distributed_sampler(dataset), caplog.at_level("WARNING"):
        wrap_with_distributed_sampler(loader, seed=0)

    assert "replacing the loader" not in caplog.text


def test_distributed_rewrap_shards_the_volume_blocked_sampler_instead_of_replacing_it(
    caplog,
) -> None:
    """The blocked order is what keeps slice-expanded volumes affordable, so DDP keeps it."""
    import itertools

    from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler

    volumes = [f"g{g}_f{i}" for g in range(4) for i in range(3)]
    container_volumes = [
        frozenset(p)
        for g in range(4)
        for p in itertools.permutations(volumes[g * 3 : g * 3 + 3], 2)
    ]
    index_map = [(c, s) for c in range(len(container_volumes)) for s in range(4)]
    dataset = TensorDataset(torch.zeros(len(index_map), 2))
    source = VolumeBlockedSliceSampler(index_map, container_volumes, max_resident_volumes=4)
    loader = DataLoader(dataset, batch_size=2, sampler=source)

    with (
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.get_world_size", return_value=2),
        caplog.at_level("WARNING"),
    ):
        rewrapped = wrap_with_distributed_sampler(loader, seed=0)

    assert isinstance(rewrapped.sampler, VolumeBlockedSliceSampler)
    assert rewrapped.sampler is not source
    assert len(rewrapped.sampler) < len(source)  # a share, not the whole epoch
    assert len(rewrapped) == (len(rewrapped.sampler) + 1) // 2
    assert "replacing the loader" not in caplog.text


def test_distributed_rewrap_shards_the_group_balanced_sampler_instead_of_replacing_it() -> None:
    """A DistributedSampler would drop the group weights silently; each rank keeps its stride."""
    from spectramr.config.schemas.enums import GroupAxis
    from spectramr.data.group_sampler import GroupBalancedSampler

    class _Tagged(TensorDataset):
        def group_indices(self) -> torch.Tensor:
            return torch.tensor([0] * 9 + [1])

    dataset = _Tagged(torch.zeros(10, 2))
    source = GroupBalancedSampler(dataset, required_axes=(GroupAxis.SITE,), plan=SeedPlan(master=4))
    loader = DataLoader(dataset, batch_size=2, sampler=source)
    rewrapped = [
        wrap_with_distributed_sampler(loader, seed=0, num_replicas=2, rank=r) for r in (0, 1)
    ]
    assert all(type(r.sampler) is GroupBalancedSampler for r in rewrapped)
    assert [len(r.sampler) for r in rewrapped] == [5, 5]
    rows = zip(*(list(r.sampler) for r in rewrapped), strict=True)
    assert [i for row in rows for i in row] == list(source)


# ── A plane queue ignores the sampler index ──


def test_a_plain_loader_over_a_plane_queue_is_refused() -> None:
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane as plane

    subjects = [plane.Subject(image=plane.ScalarImage(tensor=torch.zeros(1, 8, 8, 1))) for _ in range(4)]
    queue = plane.Queue(
        plane.SubjectsDataset(subjects),
        max_length=4,
        samples_per_volume=1,
        sampler=plane.UniformSampler((4, 4, 1)),
        start_background=False,
    )
    loader = torch.utils.data.DataLoader(queue, batch_size=1)
    with pytest.raises(ValueError, match="cannot shard a plain Queue"):
        wrap_with_distributed_sampler(loader, seed=0, num_replicas=2, rank=0)


def test_notify_epoch_sets_a_plain_distributed_sampler_epoch() -> None:
    from torch.utils.data.distributed import DistributedSampler

    dataset = TensorDataset(torch.zeros(8, 2))
    sampler = DistributedSampler(dataset, num_replicas=2, rank=0, seed=0)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)

    notify_epoch(loader, 5)

    assert sampler.epoch == 5


@pytest.mark.parametrize(("evaluation", "want"), [(False, [1, 0]), (True, [1])])
def test_a_plane_loader_serves_its_ranks_share(evaluation, want) -> None:
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane as plane

    image = plane.ScalarImage(tensor=torch.zeros(1, 4, 4, 1))
    subjects = [plane.Subject(t1=image, name=i) for i in range(3)]
    loader = plane.SubjectsLoader(plane.SubjectsDataset(subjects), batch_size=1)
    got = wrap_with_distributed_sampler(
        loader, seed=0, num_replicas=2, rank=1, evaluation=evaluation
    )
    assert isinstance(got, plane.SubjectsLoader)
    assert [int(b["name"][0]) for b in got] == want


def test_notify_epoch_reaches_a_loader_that_takes_an_epoch() -> None:
    class _EpochLoader(DataLoader):
        epoch = None

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

    loader = _EpochLoader(TensorDataset(torch.zeros(4, 2)), batch_size=2)
    notify_epoch(loader, 7)
    assert loader.epoch == 7
