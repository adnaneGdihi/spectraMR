"""A mid-epoch resume continues the epoch's sample order instead of replaying its prefix.

The loop resumes at ``notify_epoch(loader, S // L)`` then ``skip_consumed_batches(loader,
S % L)`` before ``iter(loader)``. Each case below replays that against an uninterrupted
run on a tiny synthetic dataset and compares the sample-index sequence.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from torch.utils.data import Dataset

from spectramr.data.builders.data_loader_builder import notify_epoch, wrap_with_distributed_sampler
from spectramr.data.resumable_sampler import (
    ResumableDistributedSampler,
    skip_consumed_batches,
)
from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler


class _Indices(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        return i


def _collate(batch: list[int]) -> torch.Tensor:
    return torch.tensor(batch)


def _train_loader(n: int = 23, batch_size: int = 4):
    dataset = _Indices(n)
    sampler = ResumableDistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True, seed=42)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, collate_fn=_collate
    )


def _run(loader, start: int, stop: int) -> list[list[int]]:
    """Batches the loop draws for iterations ``start+1 .. stop``, epoch by epoch."""
    length = len(loader)
    epoch = start // length
    notify_epoch(loader, epoch)
    skip_consumed_batches(loader, start % length)
    data = iter(loader)
    out = []
    for _ in range(start, stop):
        try:
            batch = next(data)
        except StopIteration:
            epoch += 1
            notify_epoch(loader, epoch)
            data = iter(loader)
            batch = next(data)
        out.append(batch.tolist())
    return out


@pytest.mark.parametrize("resume_at", [0, 1, 3, 6, 7, 13])
def test_a_resumed_train_loader_continues_the_uninterrupted_order(resume_at) -> None:
    full = _run(_train_loader(), 0, 18)
    torch.manual_seed(1234)  # the global stream at resume must not decide the order
    resumed = _run(_train_loader(), resume_at, 18)
    assert resumed == full[resume_at:]


def test_the_single_process_shuffle_is_seeded_per_epoch() -> None:
    loader = _train_loader()
    assert isinstance(loader.sampler, ResumableDistributedSampler)
    first = _run(loader, 0, len(loader))
    second = _run(_train_loader(), len(loader), 2 * len(loader))
    assert sorted(itertools.chain(*first)) == list(range(23)) and first != second


def test_the_skip_applies_to_one_epoch_only() -> None:
    loader = _train_loader()
    notify_epoch(loader, 2)
    skip_consumed_batches(loader, 2)
    assert len(list(loader)) == len(loader) - 2
    assert len(list(loader)) == len(loader)


@pytest.mark.parametrize("rank", [0, 1])
def test_a_data_parallel_shard_resumes_its_own_order(rank) -> None:
    def shard():
        return wrap_with_distributed_sampler(
            _train_loader(), shuffle=True, num_replicas=2, rank=rank, seed=42
        )

    assert isinstance(shard().sampler, ResumableDistributedSampler)
    full = _run(shard(), 0, 9)
    assert _run(shard(), 4, 9) == full[4:]


def test_a_volume_blocked_sampler_resumes_mid_epoch() -> None:
    volumes = [frozenset(p) for p in itertools.permutations(["a", "b", "c"], 2)]
    index_map = [(c, s) for c in range(len(volumes)) for s in range(4)]

    def loader():
        sampler = VolumeBlockedSliceSampler(
            index_map, volumes, max_resident_volumes=3, shuffle=True, seed=7
        )
        return torch.utils.data.DataLoader(
            _Indices(len(index_map)), batch_size=3, sampler=sampler, collate_fn=_collate
        )

    full = _run(loader(), 0, 20)
    assert _run(loader(), 11, 20) == full[11:]


def test_a_sampler_that_cannot_skip_is_reported(caplog) -> None:
    plain = torch.utils.data.DataLoader(_Indices(8), batch_size=2, shuffle=True)
    assert skip_consumed_batches(plain, 1) is False
    assert "replays its first 1 batch" in caplog.text


def test_a_skip_past_the_epoch_is_refused() -> None:
    sampler = ResumableDistributedSampler(_Indices(5), num_replicas=1, rank=0, seed=0)
    with pytest.raises(ValueError, match="cannot skip 6"):
        sampler.skip_next_epoch(6)


def test_a_sequential_sampler_shortens_only_the_resumed_epoch() -> None:
    from spectramr.data.resumable_sampler import ResumableSequentialSampler

    sampler = ResumableSequentialSampler(range(6))
    sampler.skip_next_epoch(4)
    assert list(sampler) == [4, 5]
    assert list(sampler) == list(range(6))


def test_a_patch_queue_is_advanced_by_every_served_batch() -> None:
    """The queue's stream spans epochs: it moves by S * B, the outer epoch by (S % L) * B."""
    from types import SimpleNamespace

    from spectramr.data.resumable_sampler import ResumableSequentialSampler

    advanced: list[int] = []
    queue = SimpleNamespace(advance_patches=advanced.append)
    sampler = ResumableSequentialSampler(range(10))
    loader = SimpleNamespace(dataset=queue, sampler=sampler, batch_size=2)

    assert skip_consumed_batches(loader, 3, served_batches=13) is True
    assert advanced == [26]
    assert list(sampler) == list(range(6, 10))


def test_one_epoch_can_be_cut_to_a_window_of_its_order() -> None:
    from spectramr.data.resumable_sampler import ResumableSequentialSampler

    sampler = ResumableSequentialSampler(range(10))
    sampler.skip_next_epoch(3, take=4)
    assert list(sampler) == [3, 4, 5, 6]
    assert list(sampler) == list(range(10))
