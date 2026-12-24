"""Data-parallel shares of the plane loaders: together, N ranks serve the epoch one rank would."""

from __future__ import annotations

import pytest
import torch

from tests.unit.data.plane._cases import plane

RANDOM = plane.Compose([plane.RandomFlip(axes=(0, 1, 2)), plane.RandomNoise(std=0.2)])


def _dataset(n: int):
    def subject(i: int):
        g = torch.Generator().manual_seed(i)
        image = plane.ScalarImage(tensor=torch.rand(1, 12, 12, 12, generator=g))
        return plane.Subject(t1=image, name=i)

    return plane.SubjectsDataset([subject(i) for i in range(n)], transform=RANDOM)


def _loader(n: int, *, shuffle: bool = True, batch_size: int = 1, workers: int = 0, **kw):
    loader = plane.SubjectsLoader(
        _dataset(n), batch_size=batch_size, shuffle=shuffle, num_workers=workers, **kw
    )
    loader.draw_role = "train"
    return loader


def _queue_loader(n: int, *, max_length: int = 4, start: bool = True, workers: int = 0):
    queue = plane.Queue(
        _dataset(n),
        max_length,
        3,
        plane.UniformSampler(6),
        num_workers=workers,
        start_background=False,
    )
    queue.draw_role = "train"
    if start:  # as ``director_build._queue`` does, before any rank is known
        queue._initialize_subjects_iterable()
    loader = plane.SubjectsLoader(queue, batch_size=1, drop_last=True)
    loader.draw_role = "train"
    return loader


def _items(loader, passes: int = 1) -> list[list[tuple[int, torch.Tensor]]]:
    return [
        [(int(i), x) for b in loader for i, x in zip(b["name"], b["t1"]["data"], strict=True)]
        for _ in range(passes)
    ]


@pytest.fixture(autouse=True)
def _seeded():
    with plane.draw_scope("loader", seed=7):
        yield


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize(("n", "world"), [(8, 2), (7, 2), (7, 3)])
def test_training_ranks_interleave_to_the_one_rank_epoch(n, world, shuffle, workers):
    whole = _items(_loader(n, shuffle=shuffle), passes=2)
    ranks = [
        _items(_loader(n, shuffle=shuffle, workers=workers).sharded(r, world, pad=True), passes=2)
        for r in range(world)
    ]
    for p, want in enumerate(whole):
        assert {len(r[p]) for r in ranks} == {-(-n // world)}  # equal steps, or ranks hang
        merged = [item for step in zip(*(r[p] for r in ranks), strict=True) for item in step]
        for (i, x), (j, y) in zip(merged, want + want[: len(merged) - n], strict=True):
            assert i == j and torch.equal(x, y)
    if shuffle:
        assert [i for i, _ in whole[0]] != [i for i, _ in whole[1]]


def test_evaluation_ranks_score_each_sample_once():
    ranks = [_items(_loader(7, shuffle=False).sharded(r, 3, pad=False))[0] for r in range(3)]
    assert [[i for i, _ in r] for r in ranks] == [[0, 3, 6], [1, 4], [2, 5]]


def test_a_sharded_loader_keeps_its_epoch_resume_and_settings():
    from spectramr.data.builders.data_loader_builder import notify_epoch
    from spectramr.data.resumable_sampler import skip_consumed_batches

    def rank_one():
        source = _loader(9, batch_size=2, workers=2, prefetch_factor=3, drop_last=True)
        return source.sharded(1, 2, pad=True)

    loader = rank_one()
    assert (loader.batch_size, loader.num_workers, loader.prefetch_factor) == (2, 2, 3)
    assert loader.drop_last and loader.draw_role == "train" and len(loader) == 2
    third = _items(loader, passes=4)[3]
    resumed = rank_one()
    notify_epoch(resumed, 3)
    assert skip_consumed_batches(resumed, 1)
    tail = _items(resumed)[0]
    assert len(tail) == 2
    assert all(i == j and torch.equal(x, y) for (i, x), (j, y) in zip(tail, third[2:], strict=True))


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("workers", [0, 2])
def test_queue_ranks_split_the_subjects_of_every_pass(workers, start):
    whole = [_queue_loader(6).dataset._pass_order(p, _root()) for p in range(2)]
    for r in (0, 1):
        # A fill of one whole share: a shorter one spills into the next epoch, on one rank too.
        loader = _queue_loader(6, max_length=9, start=start, workers=workers)
        loader = loader.sharded(r, 2, pad=True)
        assert len(loader) == 9  # 3 subjects x 3 patches
        for p, served in enumerate(_items(loader, passes=2)):
            assert sorted(i for i, _ in served) == sorted(whole[p][r::2] * 3)
        loader.dataset.close()


def _root():
    from spectramr.data.plane import draws

    return draws.loader_seed("train")


def test_a_sharded_queue_resumes_on_its_own_stream():
    from spectramr.data.resumable_sampler import skip_consumed_batches

    full = [x for p in _items(_queue_loader(6).sharded(1, 2, pad=True), passes=2) for x in p]
    for served in (1, 4, 9, 13):
        loader = _queue_loader(6).sharded(1, 2, pad=True)
        assert skip_consumed_batches(loader, served % 9, served_batches=served)
        got = [x for p in _items(loader, passes=2 - served // 9) for x in p]
        assert len(got) == len(full) - served
        for (i, x), (j, y) in zip(got, full[served:], strict=True):
            assert i == j and torch.equal(x, y), served


def test_the_queue_record_names_its_rank():
    loader = _queue_loader(6).sharded(1, 2, pad=True)
    record = loader.dataset.provenance_counts()
    assert (record["dp_rank"], record["dp_world"], record["subjects_per_rank"]) == (1, 2, 3)


def test_unequal_patch_counts_are_refused():
    from spectramr.data.stage_common.volume_ops import NUM_SAMPLES

    loader = _queue_loader(4, start=False)
    loader.dataset.subjects_dataset._subjects[0][NUM_SAMPLES] = 5
    with pytest.raises(ValueError, match="different patch counts"):
        loader.sharded(0, 2, pad=True)


def test_what_cannot_be_split_is_refused():
    with pytest.raises(ValueError, match="only once"):
        _loader(4).sharded(0, 2, pad=True).sharded(0, 2, pad=True)
    with pytest.raises(ValueError, match="only once"):
        plane.SubjectsLoader(_dataset(4), sampler=[0, 1]).sharded(0, 2, pad=True)
    with pytest.raises(ValueError, match="rank 2 of world size 2"):
        _loader(4).sharded(2, 2, pad=True)
    with pytest.raises(ValueError, match="no batch"):
        _loader(4, batch_size=4, drop_last=True).sharded(0, 2, pad=True)
    queued = _queue_loader(4)
    with pytest.raises(ValueError, match="pad=True"):
        queued.sharded(0, 2, pad=False)
    queued.sharded(0, 2, pad=True)
    with pytest.raises(RuntimeError, match="sharded once"):
        queued.sharded(0, 2, pad=True)


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize(("cap", "batch_size"), [(4, 1), (2, 3), (9, 2)])
def test_a_validation_cap_scores_what_one_rank_would(cap, batch_size, shuffle):
    """PLANTED: a per-rank cap would score ``cap`` batches on every rank."""
    from contextlib import ExitStack

    from spectramr.pipelines.training.validation.setup import _cap_validation_loader

    def scored(loader) -> list[int]:
        with ExitStack() as scope:
            capped = _cap_validation_loader(loader, cap, scope)
            return [int(i) for b in capped for i in b["name"]]

    whole = scored(_loader(10, shuffle=shuffle, batch_size=batch_size))
    ranks = [
        _loader(10, shuffle=shuffle, batch_size=batch_size).sharded(r, 2, pad=False) for r in (0, 1)
    ]
    assert [scored(r) for r in ranks] == [whole[0::2], whole[1::2]]
    assert [len(r.sampler) for r in ranks] == [5, 5]  # the cap ends with its scope


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_an_evaluation_share_that_leaves_a_rank_idle_is_refused_on_every_rank(rank):
    with pytest.raises(ValueError, match="would score nothing"):
        _loader(2, shuffle=False).sharded(rank, 3, pad=False)
    loader = _loader(6, shuffle=False).sharded(rank, 3, pad=False)
    with pytest.raises(ValueError, match="would score nothing"), loader.sampler.limited(2):
        pass
    assert len(loader.sampler) == 2
