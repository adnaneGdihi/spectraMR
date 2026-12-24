"""``run_validation_batches``: the validation feed is the loader at depth 0, a prefetcher above."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.pipelines.training.loop import device_feed
from spectramr.pipelines.training.validation import loop


class _FakePrefetcher:
    built: ClassVar[list] = []

    def __init__(self, batches, device, depth, host_keys, stream=None):
        self.closed = False
        self.gen = iter(list(batches))
        _FakePrefetcher.built.append(self)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.gen)

    def close(self):
        self.closed = True


class _Loader:
    def __init__(self, n):
        self.items = [{"input": i} for i in range(n)]
        self.iterated = 0

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        for item in self.items:
            self.iterated += 1
            yield item


def _vp(depth, cap=None):
    return SimpleNamespace(
        _ema_swap_context=nullcontext,
        _max_val_batches=cap,
        batch_rows=None,
        _batch_axes=None,
        _held_out=None,
        _embeds=None,
        _mem_trace=None,
        capture_images=False,
        _pre_visual_ids=None,
        _gen_timesteps_cache={},
        _device_prefetch=depth,
    )


def _run(monkeypatch, loader, device, vp):
    seen = []

    def _stage(batch, *_):
        seen.append(batch)
        raise ValueError("stop here")  # logged and skipped; only the feed is under test

    monkeypatch.setattr(loop, "_stage_validation_batch", _stage)
    monkeypatch.setattr(loop, "split_padded_batches", lambda x: x)
    pipeline = SimpleNamespace(
        data_loaders={"val": loader},
        device=device,
        config=SimpleNamespace(logging=None),
        batch_layout_check=None,
    )
    loop.run_validation_batches(
        vp, None, pipeline, object(), 0, "val", {}, {}, {}, 0, 0, 0, 0, None, None
    )
    return seen


@pytest.fixture
def fake(monkeypatch):
    _FakePrefetcher.built = []
    ext = SimpleNamespace(DevicePrefetcher=_FakePrefetcher, to_device=lambda batch, *_: batch)
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: ext)
    monkeypatch.setattr(CudaBackend, "new_stream", lambda self, device: object())
    return _FakePrefetcher


def test_depth_zero_scores_the_loader_batches_without_a_prefetcher(monkeypatch, fake) -> None:
    seen = _run(monkeypatch, _Loader(3), torch.device("cpu"), _vp(0))
    assert seen == [{"input": 0}, {"input": 1}, {"input": 2}]
    assert fake.built == []


def test_depth_above_zero_on_cpu_raises_naming_the_validation_knob(monkeypatch, fake) -> None:
    with pytest.raises(ValueError, match=r"validation\.loader\.device_prefetch=2"):
        _run(monkeypatch, _Loader(3), torch.device("cpu"), _vp(2))


def test_a_capped_pass_closes_the_feed(monkeypatch, fake) -> None:
    seen = _run(monkeypatch, _Loader(5), torch.device("cuda"), _vp(2, cap=2))
    assert len(seen) == 2
    assert len(fake.built) == 1 and fake.built[0].closed


@pytest.mark.parametrize("rows", [None, object()])
def test_per_slice_scoring_is_on_exactly_when_rows_are_written(monkeypatch, fake, rows) -> None:
    from spectramr.core.metrics.sample_scores import scoring_per_sample

    flags = []
    monkeypatch.setattr(loop, "expand_depth", lambda x: x)

    def _stage(batch, *_):
        flags.append(scoring_per_sample())
        raise ValueError("stop here")

    monkeypatch.setattr(loop, "_stage_validation_batch", _stage)
    monkeypatch.setattr(loop, "split_padded_batches", lambda x: x)
    vp = _vp(0)
    vp.batch_rows = rows
    pipeline = SimpleNamespace(
        data_loaders={"val": _Loader(2)},
        device=torch.device("cpu"),
        config=SimpleNamespace(logging=None),
        batch_layout_check=None,
    )
    loop.run_validation_batches(
        vp, None, pipeline, object(), 0, "val", {}, {}, {}, 0, 0, 0, 0, None, None
    )
    assert flags == [rows is not None] * 2
    assert not scoring_per_sample(), "the scope closes with the pass"


@pytest.mark.parametrize(("on_device", "order"), [(False, ["cut", "feed"]), (True, ["feed", "cut"])])
def test_rows_are_cut_after_the_feed_when_the_chain_runs_there(monkeypatch, on_device, order) -> None:
    """The device chain takes whole loader batches, so a cut before it would split its draws."""
    seen = []

    class _Feed(list):
        def close(self):
            pass

    monkeypatch.setattr(loop, "chain_on_device", lambda loader: on_device)
    monkeypatch.setattr(loop, "_scored_rows", lambda x, per_slice: seen.append("cut") or x)
    monkeypatch.setattr(loop, "open_feed", lambda x, *a, **k: seen.append("feed") or _Feed())
    pipeline = SimpleNamespace(
        data_loaders={"val": _Loader(2)},
        device=torch.device("cpu"),
        config=SimpleNamespace(logging=None),
        batch_layout_check=None,
    )
    loop.run_validation_batches(
        _vp(0), None, pipeline, object(), 0, "val", {}, {}, {}, 0, 0, 0, 0, None, None
    )
    assert seen == order
