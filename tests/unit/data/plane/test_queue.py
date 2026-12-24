"""Queue: torchio's bookkeeping, draws keyed per subject visit, thread-count independence."""

from __future__ import annotations

import pickle

import pytest
import torch

from tests.unit.data.plane._cases import plane
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")


def _subject(tio, i: int):
    g = torch.Generator().manual_seed(i)
    return tio.Subject(
        t1=tio.ScalarImage(tensor=torch.rand(1, 12, 12, 12, generator=g)), name=f"s{i}"
    )


def _queue(tio, *, n=5, max_length=4, spv=3, workers=0, shuffle=False, transform=None):
    dataset = tio.SubjectsDataset([_subject(tio, i) for i in range(n)], transform=transform)
    return tio.Queue(
        dataset,
        max_length=max_length,
        samples_per_volume=spv,
        sampler=tio.UniformSampler(6),
        num_workers=workers,
        shuffle_subjects=shuffle,
        shuffle_patches=shuffle,
    )


def _epochs(tio, queue, passes=2, batch_size=2):
    loader = tio.SubjectsLoader(queue, batch_size=batch_size, num_workers=0)
    return [b for _ in range(passes) for b in loader]


@pytest.mark.parametrize(("max_length", "spv", "n"), [(4, 3, 5), (3, 3, 4), (7, 2, 6), (2, 1, 3)])
def test_subject_order_and_counts_are_the_owners(max_length, spv, n):
    torch.manual_seed(0)
    want = _epochs(volumes, _queue(volumes, n=n, max_length=max_length, spv=spv))
    with plane.draw_scope("queue", seed=1):
        got = _epochs(plane, _queue(plane, n=n, max_length=max_length, spv=spv))
    assert [b["name"] for b in got] == [b["name"] for b in want]


def _locations(max_length):
    with plane.draw_scope("queue", seed=2):
        batches = _epochs(plane, _queue(plane, max_length=max_length), batch_size=1)
    return [(b["name"][0], b[plane.LOCATION][0].tolist()) for b in batches]


def test_patch_positions_do_not_depend_on_max_length():
    assert _locations(3) == _locations(4) == _locations(9)


def _full(workers):
    transform = plane.Compose([plane.RandomFlip(axes=(0, 1, 2)), plane.RandomNoise(std=0.2)])
    with plane.draw_scope("queue", seed=3):
        queue = _queue(plane, n=7, workers=workers, shuffle=True, transform=transform)
        return _epochs(plane, queue, passes=3, batch_size=4)


def test_a_full_pass_is_bitwise_at_one_and_four_threads():
    one, four = _full(1), _full(4)
    assert len(one) == len(four) == 3 * 6
    for a, b in zip(one, four, strict=True):
        assert a["name"] == b["name"]
        assert torch.equal(a["t1"]["data"], b["t1"]["data"])
        assert torch.equal(a[plane.LOCATION], b[plane.LOCATION])
    first, second = one[:6], one[6:12]
    assert [b["name"] for b in first] != [b["name"] for b in second]


def test_queue_pickles_like_the_owners():
    with plane.draw_scope("queue", seed=4):
        idle = pickle.loads(pickle.dumps(_idle()))
        assert idle.max_length == 4 and len(idle) == 15
        with pytest.raises(NotImplementedError, match="pickled"):
            pickle.dumps(_queue(plane, workers=2))


def _idle():
    dataset = plane.SubjectsDataset([_subject(plane, i) for i in range(5)])
    return plane.Queue(dataset, 4, 3, plane.UniformSampler(6), start_background=False)


def test_a_threaded_loader_cannot_pop_the_queue():
    with plane.draw_scope("queue", seed=5):
        loader = plane.SubjectsLoader(_queue(plane), num_workers=2)
        with pytest.raises(RuntimeError, match="num_workers=0"):
            iter(loader)


def test_a_visit_larger_than_the_queue_fails_on_the_worker_naming_the_stage():
    with plane.draw_scope("queue", seed=6):
        queue = _queue(plane, max_length=2, spv=3, workers=2)
        with pytest.raises(ValueError, match="max_length=2") as info:
            _epochs(plane, queue, passes=1)
    # the subject loader's worker names the visit; the loader popping the queue names its item
    assert info.value.__notes__ == [
        "spectramr.data.plane loader: sample 0, pass 0, stage 'sample'",
        "spectramr.data.plane loader: sample 0, pass 0, stage 'getitem'",
    ]


@pytest.mark.parametrize("kind", ["UniformSampler", "WeightedSampler", "LabelSampler"])
def test_a_subclassed_sampler_is_refused(kind):
    from spectramr.data.plane_spec.errors import PlaneRefused

    subclass = type(kind, (getattr(plane, kind),), {})
    args = (6,) if kind == "UniformSampler" else (6, "seg")
    with pytest.raises(PlaneRefused) as info:
        plane.Queue(_dataset_of(plane.SubjectsDataset), 4, 3, subclass(*args))
    text = str(info.value)
    assert f"{subclass.__module__}.{kind} is not a supported queue sampler" in text
    assert "UniformSampler, WeightedSampler or LabelSampler (those exact classes" in text


class _OwnItems(plane.SubjectsDataset):
    """A subject dataset with its own ``__getitem__``: its items are lifted from ``dataset[i]``."""

    def __getitem__(self, index):
        return super().__getitem__(index)


def _dataset_of(cls, transform=None):
    g = torch.Generator().manual_seed(3)
    subjects = [
        plane.Subject(
            t1=plane.ScalarImage(tensor=torch.rand(1, 12, 12, 12, generator=g)),
            seg=plane.LabelMap(tensor=(torch.rand(1, 12, 12, 12, generator=g) > 0.5).float()),
            name=f"s{i}",
        )
        for i in range(4)
    ]
    return cls(subjects, transform=transform)


@pytest.mark.parametrize("kind", ["UniformSampler", "WeightedSampler", "LabelSampler"])
def test_a_visit_of_getitem_items_matches_the_stock_chain_visit(kind):
    """The visit after ``dataset[i]`` draws the patches the visit after the stage chain draws."""
    sampler = getattr(plane, kind)(6) if kind == "UniformSampler" else getattr(plane, kind)(6, "seg")

    def run(cls):
        transform = plane.Compose([plane.RandomFlip(axes=(0, 1, 2)), plane.RandomNoise(std=0.1)])
        with plane.draw_scope("queue", seed=1):
            q = plane.Queue(
                _dataset_of(cls, transform), max_length=4, samples_per_volume=3, sampler=sampler,
                num_workers=2, shuffle_subjects=True, shuffle_patches=True,
            )  # fmt: skip
            return _epochs(plane, q, passes=2)

    stock, own = run(plane.SubjectsDataset), run(_OwnItems)
    assert len(stock) == len(own) == 12
    for a, b in zip(stock, own, strict=True):
        assert a["name"] == b["name"]
        assert torch.equal(a["location"], b["location"])
        assert torch.equal(a["t1"]["data"], b["t1"]["data"])


def test_a_queues_role_is_refused_once_its_first_pass_started():
    with plane.draw_scope("queue", seed=3):
        queue = _queue(plane)
        with pytest.raises(RuntimeError, match="before its first subject pass"):
            queue.draw_role = "train"


def _resumed(
    workers: int, served: int, per_epoch: int = 21, epochs: int = 2, role: str | None = None
) -> list:
    """The patches a loader over a fresh queue yields after a resume ``served`` patches in."""
    from spectramr.data.resumable_sampler import skip_consumed_batches

    transform = plane.Compose([plane.RandomFlip(axes=(0, 1, 2)), plane.RandomNoise(std=0.2)])
    with plane.draw_scope("queue", seed=7):
        dataset = plane.SubjectsDataset([_subject(plane, i) for i in range(7)], transform=transform)
        queue = plane.Queue(
            dataset, 4, 3, plane.UniformSampler(6), num_workers=workers, start_background=False
        )
        queue.draw_role = role
        loader = plane.SubjectsLoader(queue, batch_size=1)
        loader.draw_role = role
        assert skip_consumed_batches(loader, served % per_epoch, served_batches=served)
        batches = [b for _ in range(epochs - served // per_epoch) for b in loader]
    return [(b["name"], b[plane.LOCATION], b["t1"]["data"]) for b in batches]


@pytest.mark.parametrize("role", [None, "train"])
@pytest.mark.parametrize("workers", [0, 2])
def test_a_resumed_queue_serves_the_uninterrupted_stream_from_the_skip_point(workers, role):
    """Skip points: the first fill, inside a fill, a visit carried across fills, a pass edge."""
    full = _resumed(workers, 0, role=role)
    assert len(full) == 42
    if role is not None:
        other = _resumed(workers, 0, role="val")
        assert not any(torch.equal(a[2], b[2]) for a, b in zip(full, other, strict=True))
    for served in (1, 4, 5, 8, 20, 21, 22, 33):
        got = _resumed(workers, served, role=role)
        assert len(got) == len(full) - served, served
        for (name, loc, data), (w_name, w_loc, w_data) in zip(got, full[served:], strict=True):
            assert name == w_name and torch.equal(loc, w_loc), served
            assert torch.equal(data, w_data), served


def test_a_resume_over_a_custom_subject_sampler_is_refused_by_name():
    from spectramr.data.plane_spec.errors import PlaneRefused
    from spectramr.data.resumable_sampler import skip_consumed_batches

    dataset = plane.SubjectsDataset([_subject(plane, i) for i in range(5)])
    with plane.draw_scope("queue", seed=5):
        queue = plane.Queue(
            dataset, 4, 3, plane.UniformSampler(6), subject_sampler=[4, 3, 2, 1, 0],
            shuffle_subjects=False, start_background=False,
        )  # fmt: skip
        loader = plane.SubjectsLoader(queue, batch_size=2)
        with pytest.raises(PlaneRefused) as err:
            skip_consumed_batches(loader, 1, served_batches=3)
    assert (err.value.area, err.value.kind, err.value.option) == (
        "loader",
        "queue",
        "subject_sampler",
    )
