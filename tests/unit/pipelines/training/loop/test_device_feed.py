"""``open_feed``: depth 0 is the loader's iterator, depth > 0 wraps it in a DevicePrefetcher."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.data.batch_types import HOST_KEYS
from spectramr.pipelines.training.loop import device_feed

CUDA = torch.device("cuda")


class _FakePrefetcher:
    built: ClassVar[list] = []

    def __init__(
        self, batches, device, depth, stream, host_keys, on_device=None, background=False
    ):
        self.args = (device, depth, host_keys)
        self.on_device, self.background = on_device, background
        self.stream = stream
        self.batches = list(batches)
        _FakePrefetcher.built.append(self)

    def __iter__(self):
        return iter(self.batches)


@pytest.fixture
def fake(monkeypatch):
    _FakePrefetcher.built = []
    ext = SimpleNamespace(DevicePrefetcher=_FakePrefetcher, to_device=lambda batch, *_: batch)
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: ext)
    # A CPU stand-in for a CUDA stream: one new object per construction.
    monkeypatch.setattr(CudaBackend, "new_stream", lambda self, device: object())
    return _FakePrefetcher


class _Owner:
    """A weak-referenceable run-scoped owner, like the training pipeline."""


def test_depth_zero_copies_each_batch_through_to_device_without_a_prefetcher(
    monkeypatch, fake
) -> None:
    moves = []
    fake_ext = SimpleNamespace(
        DevicePrefetcher=fake,
        to_device=lambda batch, device, nb, stream, host: moves.append((device, nb, stream, host))
        or {**batch, "moved": True},
    )
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: fake_ext)
    out = list(device_feed.open_feed([{"input": 1, "has_target": True}], "cpu", 0))
    assert out == [{"input": 1, "has_target": True, "moved": True}]
    assert moves == [(torch.device("cpu"), True, None, frozenset({"has_target"}))]
    assert fake.built == []


def test_depth_zero_moves_the_real_batch_once_and_keeps_aliases_and_host_keys() -> None:
    base = torch.arange(8.0)
    batch = {"input": base[:4], "target": base[:4], "has_target": torch.tensor([True])}
    (moved,) = device_feed.open_feed([batch], "meta", 0)
    assert moved["input"].untyped_storage().data_ptr() == moved["target"].untyped_storage().data_ptr()
    assert moved["has_target"] is batch["has_target"]


class _Movable:
    def __init__(self, device="cpu"):
        self.device = device

    def to(self, device, non_blocking=False):
        return _Movable(device)


def test_a_top_level_object_is_moved_by_its_own_to_or_carried_at_every_depth(fake) -> None:
    path = object()
    batch = {"input": torch.ones(1), "graph": _Movable(), "path": path}
    (moved,) = device_feed.open_feed([batch], "meta", 0)
    assert moved["graph"].device == torch.device("meta") and moved["path"] is path
    out = list(device_feed.open_feed([dict(batch)], CUDA, 1, owner=_Owner()))
    assert out[0]["graph"].device == CUDA and out[0]["path"] is path
    assert fake.built[-1].args[2] == frozenset({"graph", "path"})


def test_depth_zero_closes_the_previous_feed_and_its_loader_iterator(fake) -> None:
    closed = []

    def loader():
        try:
            yield {"input": 1}
            yield {"input": 2}
        finally:
            closed.append(True)

    feed = device_feed.open_feed(loader(), "cpu", 0)
    next(feed)
    device_feed.open_feed(iter([]), "cpu", 0, previous=feed)
    assert closed == [True]


def test_depth_above_zero_on_a_cpu_device_raises(fake) -> None:
    with pytest.raises(ValueError, match="device_prefetch=2"):
        device_feed.open_feed(iter([{"input": 1}]), torch.device("cpu"), 2)


def test_the_previous_feed_is_closed_and_batches_flow_in_order(fake) -> None:
    closed = []
    prev = SimpleNamespace(close=lambda: closed.append(True))
    out = device_feed.open_feed(
        iter([{"input": 1}, {"input": 2}]), CUDA, 2, previous=prev, owner=_Owner()
    )
    assert closed == [True]
    assert list(out) == [{"input": 1}, {"input": 2}]
    assert fake.built[0].args[:2] == (CUDA, 2)


def test_host_keys_forward_only_those_the_batch_carries(fake) -> None:
    next(device_feed.open_feed(iter([{"input": 1, "has_target": 1}]), CUDA, 1, owner=_Owner()))
    assert fake.built[-1].args[2] == frozenset({"has_target"})
    next(device_feed.open_feed(iter([dict.fromkeys(HOST_KEYS | {"input"}, 1)]), CUDA, 1, owner=_Owner()))
    assert fake.built[-1].args[2] == HOST_KEYS
    next(device_feed.open_feed(iter([{"input": 1}]), CUDA, 1, owner=_Owner()))
    assert fake.built[-1].args[2] == frozenset()


@pytest.mark.parametrize("depth", [0, 2])
def test_a_feed_closed_before_its_first_batch_has_read_none(fake, depth) -> None:
    class Loader:
        read, closed = 0, 0

        def __iter__(self):
            return self

        def __next__(self):
            self.read += 1
            return {"input": 1}

        def close(self):
            self.closed += 1

    loader = Loader()
    device_feed.open_feed(loader, CUDA, depth, owner=_Owner()).close()
    assert loader.read == 0 and loader.closed == 1


def test_an_empty_loader_yields_an_empty_feed(fake) -> None:
    assert list(device_feed.open_feed(iter([]), CUDA, 1, owner=_Owner())) == []


def test_the_knob_name_reaches_the_error(fake) -> None:
    with pytest.raises(ValueError, match=r"validation\.loader\.device_prefetch=1"):
        device_feed.open_feed(
            iter([{"input": 1}]), torch.device("cpu"), 1, knob="validation.loader.device_prefetch"
        )


def test_every_pass_of_one_owner_reuses_one_stream_per_knob(fake) -> None:
    owner, other = _Owner(), _Owner()
    for _ in range(3):
        list(device_feed.open_feed(iter([{"input": 1}]), CUDA, 2, owner=owner))
    list(
        device_feed.open_feed(
            iter([{"input": 1}]), CUDA, 2, owner=owner, knob="validation.loader.device_prefetch"
        )
    )
    list(device_feed.open_feed(iter([{"input": 1}]), CUDA, 2, owner=other))
    train = {id(p.stream) for p in fake.built[:3]}
    assert len(train) == 1
    assert fake.built[3].stream is not fake.built[0].stream
    assert fake.built[4].stream is not fake.built[0].stream


def test_a_stand_in_owner_without_weakrefs_still_reuses_its_stream(fake) -> None:
    owner = SimpleNamespace()
    for _ in range(2):
        list(device_feed.open_feed(iter([{"input": 1}]), CUDA, 1, owner=owner))
    assert fake.built[0].stream is fake.built[1].stream


def test_depth_above_zero_without_an_owner_raises(fake) -> None:
    with pytest.raises(ValueError, match="owner"):
        device_feed.open_feed(iter([{"input": 1}]), CUDA, 1)


def test_both_depth_knobs_default_to_two() -> None:
    from spectramr.config.schemas.data.loader import DataLoaderConfigSchema
    from spectramr.config.schemas.validation import ValidationLoaderConfigSchema

    assert DataLoaderConfigSchema().device_prefetch == 2
    assert ValidationLoaderConfigSchema().device_prefetch == 2


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_an_unset_depth_resolves_to_zero_off_cuda_and_is_logged_once(
    monkeypatch, caplog, device
) -> None:
    from spectramr.config.schemas.data.loader import DataLoaderConfigSchema

    monkeypatch.setattr(device_feed, "_RESOLVED_LOGGED", set())
    knob = "data.loader.device_prefetch"
    with caplog.at_level("INFO", logger=device_feed.__name__):
        assert device_feed.resolve_feed_depth(DataLoaderConfigSchema(), device, knob) == 0
        assert device_feed.resolve_feed_depth(None, device, knob) == 0
    assert sum("[FEED]" in r.message for r in caplog.records) == 1


def test_a_set_depth_is_kept_on_every_device_and_an_unset_one_on_cuda() -> None:
    from spectramr.config.schemas.data.loader import DataLoaderConfigSchema

    knob = "data.loader.device_prefetch"
    explicit = DataLoaderConfigSchema(device_prefetch=2)
    assert device_feed.resolve_feed_depth(explicit, "cpu", knob) == 2
    assert device_feed.resolve_feed_depth(DataLoaderConfigSchema(device_prefetch=0), "cuda", knob) == 0
    assert device_feed.resolve_feed_depth(DataLoaderConfigSchema(), "cuda", knob) == 2
    # A set depth > 0 on the CPU still raises at the feed.
    with pytest.raises(ValueError, match="device_prefetch=2"):
        device_feed.open_feed([{"input": 1}], "cpu", device_feed.resolve_feed_depth(explicit, "cpu", knob))


def test_a_training_batch_is_fed_whole_with_its_metadata_host_keys_and_axes() -> None:
    from spectramr.data.batch_types import TrainingBatch

    base = torch.arange(8.0)
    flag = torch.tensor([True])
    batch = TrainingBatch(
        input=base[:4], target=None, axes=frozenset(), metadata={"kspace": base[:4], "has_target": flag}
    )
    (moved,) = device_feed.open_feed([batch], "meta", 0)
    assert isinstance(moved, TrainingBatch) and moved.axes == frozenset() and moved.target is None
    assert moved.input.device.type == "meta" and moved.metadata["has_target"] is flag
    assert moved.input.untyped_storage().data_ptr() == moved.metadata["kspace"].untyped_storage().data_ptr()
    assert set(moved.metadata) == {"kspace", "has_target"}


class _Work:
    """A loader batch's chain work: it marks what it finished."""

    def finish(self, moved, host):
        return {"input": moved["\0parts"][0]["input"], "finished_from": host is not None}


def test_a_raw_batch_is_transformed_right_after_its_copy_at_every_depth(fake) -> None:
    raw = [{"\0parts": [{"input": i}], device_feed.WORK: _Work()} for i in range(2)]
    done = [{"input": i, "finished_from": True} for i in range(2)]
    assert list(device_feed.open_feed(raw, "cpu", 0)) == done
    list(device_feed.open_feed(raw, CUDA, 2, owner=_Owner()))
    (feed,) = fake.built
    assert feed.on_device(raw[1], raw[1]) == done[1], "the chain runs on the copy's stream"
    assert feed.background, "a refill's wait is not the training thread's"


def test_a_finished_batch_gets_no_device_hook(fake) -> None:
    list(device_feed.open_feed([{"input": 1}], CUDA, 2, owner=_Owner()))
    assert fake.built[0].on_device is None


@pytest.mark.parametrize("depth", [0, 2])
def test_the_data_checks_are_settled_at_each_hand_off_and_waited_for_at_the_end(
    monkeypatch, fake, depth
) -> None:
    calls = []
    monkeypatch.setattr(device_feed, "settle", lambda block=False: calls.append(block))
    device = CUDA if depth else torch.device("cpu")
    list(device_feed.open_feed([{"input": 1}, {"input": 2}], device, depth, owner=_Owner()))
    assert calls == [False, False, True]


def test_a_whole_volume_is_let_go_before_the_next_one_is_copied(monkeypatch) -> None:
    """The validation path at depth 0: cut rows, the progress wrapper and the feed hold no view."""
    import weakref

    from spectramr.infrastructure.logging.progress import make_progress
    from spectramr.pipelines.training.validation.loop import _scored_rows

    alive: list = []
    held = []

    def copy(batch, *_):
        held.append(sum(ref() is not None for ref in alive))
        moved = {k: v.clone() for k, v in batch.items()}
        alive.append(weakref.ref(moved["input"].untyped_storage()))
        return moved

    ext = SimpleNamespace(to_device=copy)
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: ext)
    volumes = ({"input": torch.ones(1, 2, 4, 4, 3), "target": torch.ones(1, 2, 4, 4, 3)} for _ in range(3))
    rows = _scored_rows(device_feed.open_feed(volumes, "cpu", 0), per_slice=True)
    n = 0
    for row in make_progress(rows, None):
        n += row["input"].shape[0]
        row = None
    assert n == 9 and held == [0, 0, 0]


@pytest.mark.parametrize(("depth_axis", "ahead"), [(3, False), (1, True)])
def test_a_device_chain_feeds_whole_volumes_one_at_a_time_when_asked(
    monkeypatch, fake, depth_axis, ahead
) -> None:
    from spectramr.data.plane.device_chain import PARTS, WORK

    stamp: dict = {}
    work = SimpleNamespace(chain=SimpleNamespace(stamp=stamp), finish=lambda moved, host: {"n": 1})
    image = {"data": torch.ones(1, 2, 4, 4, depth_axis), "affine": torch.eye(4)}
    raw = {PARTS: [{"input": image}], WORK: work}
    monkeypatch.setattr(device_feed, "served_batches", iter)
    feed = device_feed.open_feed([raw, raw], CUDA, 2, owner=_Owner(), volumes_ahead=False)
    assert len(list(feed)) == 2
    assert bool(fake.built) is ahead and stamp == ({} if ahead else {"device_prefetch": 0})
