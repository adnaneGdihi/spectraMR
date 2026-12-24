"""``fetch_batch`` at an epoch boundary rebuilds the feed and closes the exhausted one."""

from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.pipelines.loader_wait import LoaderWaitMonitor
from spectramr.pipelines.training.loop import device_feed
from spectramr.pipelines.training.loop.batch import fetch_batch


class _Feed:
    def __init__(self, batches, device, depth, host_keys, stream=None):
        self.batches, self.closed = batches, False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.batches)

    def close(self):
        self.closed = True


def test_the_epoch_rebuild_wraps_the_new_pass_and_closes_the_old_feed(monkeypatch) -> None:
    built = []

    def prefetcher(*args, **kw):
        built.append(_Feed(*args, **kw))
        return built[-1]

    ext = SimpleNamespace(DevicePrefetcher=prefetcher, to_device=lambda batch, *_: batch)
    monkeypatch.setattr(device_feed, "extension_for", lambda *a, **k: ext)
    monkeypatch.setattr(CudaBackend, "new_stream", lambda self, device: object())
    loader = DataLoader(TensorDataset(torch.arange(2.0)), batch_size=1)
    old = _Feed(iter(()), None, 1, frozenset())
    ctx = SimpleNamespace(
        _fetch_started=None,
        _fetch_wait=0.0,
        _loader_wait=LoaderWaitMonitor(),
        data_epoch=0,
        data_iter=old,
        is_sanity_check=False,
        train_loader=loader,
        train_loader_len=2,
        pipeline=SimpleNamespace(device=torch.device("cuda")),
        config=SimpleNamespace(data=SimpleNamespace(loader=SimpleNamespace(device_prefetch=1))),
        _feed_depth=1,
    )
    fetch_batch(ctx, iteration=2)
    assert old.closed and len(built) == 1 and ctx.data_iter is not old and ctx.data_epoch == 1
    assert float(ctx.batch[0]) == 0.0
