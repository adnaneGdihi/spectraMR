"""Fetching the next training batch and rebuilding the iterator at an epoch boundary."""

from __future__ import annotations

import time

from spectramr.core import cpu_meter
from spectramr.data.plane.device_chain import served_batches
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.device_feed import open_feed
from spectramr.pipelines.training.loop.prepare_run import _set_sampler_epoch


def fetch_batch(ctx: LoopContext, iteration) -> None:
    _fetch_started = ctx._fetch_started
    _fetch_wait = ctx._fetch_wait
    _loader_wait = ctx._loader_wait
    data_epoch = ctx.data_epoch
    data_iter = ctx.data_iter
    is_sanity_check = ctx.is_sanity_check
    train_loader = ctx.train_loader
    train_loader_len = ctx.train_loader_len
    _fetch_now = time.perf_counter()
    if _fetch_started is not None:
        _loader_wait.record(_fetch_wait, _fetch_now - _fetch_started)
    _fetch_started = _fetch_now
    try:
        batch = next(data_iter)
    except StopIteration:
        # Epoch boundary: rebuild the iterator so the sampler
        # reshuffles. Notify DistributedSampler/etc. of the new
        # epoch so DDP ranks shuffle consistently.
        if not is_sanity_check:
            data_epoch += 1
            _set_sampler_epoch(train_loader, data_epoch)
            data_iter = open_feed(
                served_batches(train_loader),
                ctx.pipeline.device,
                ctx._feed_depth,
                previous=data_iter,
                owner=ctx.pipeline,
            )
        batch = next(data_iter)
    _fetch_wait = time.perf_counter() - _fetch_now
    cpu_meter.add_wait("loader", _fetch_wait)
    epoch = iteration // train_loader_len
    ctx._fetch_started = _fetch_started
    ctx._fetch_wait = _fetch_wait
    ctx.batch = batch
    ctx.data_epoch = data_epoch
    ctx.data_iter = data_iter
    ctx.epoch = epoch
