"""Train loader mode, sampler epoch and the data iterator."""

from __future__ import annotations

from itertools import cycle
from typing import Any

import torch

from spectramr.data.plane.device_chain import served_batches
from spectramr.data.plane.device_host import host_batches
from spectramr.data.resumable_sampler import skip_consumed_batches
from spectramr.pipelines.training.loop.context import LoopContext
from spectramr.pipelines.training.loop.device_feed import open_feed, resolve_feed_depth


def _set_sampler_epoch(loader: Any, current_epoch: int) -> None:
    """Notify the loader of the new epoch, so each epoch reshuffles across ranks.

    Delegates to ``data_loader_builder.notify_epoch``, which reaches the sampler;
    without it every DDP epoch repeats one shuffle. A patch queue numbers its own
    subject passes and takes no epoch.
    """
    from spectramr.data.builders.data_loader_builder import notify_epoch

    notify_epoch(loader, current_epoch)


def prepare_loaders(ctx: LoopContext) -> None:
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    pipeline = ctx.pipeline
    # Setup
    if is_sanity_check:
        pipeline.models.get("generator").eval()
        if logging_service:
            logging_service.log_info(
                "🧪 SANITY CHECK MODE: Generator set to eval() to freeze BatchNorm and zero Dropout."
            )
    else:
        pipeline.models.get("generator").train()
    # Scaler comes from pipeline
    scaler = getattr(pipeline, "scaler", None)

    # 🧪 SANITY CHECK OVERRIDE: Capture single batch and repeat infinitely
    train_loader = pipeline.data_loaders.get("train")
    _has_train_loader = bool(train_loader and len(train_loader) > 0)
    train_loader_len = len(train_loader) if _has_train_loader else 1
    ctx._has_train_loader = _has_train_loader
    ctx.scaler = scaler
    ctx.train_loader = train_loader
    ctx.train_loader_len = train_loader_len


def build_data_iter(ctx: LoopContext) -> None:
    config = ctx.config
    is_sanity_check = ctx.is_sanity_check
    logging_service = ctx.logging_service
    start_iteration = ctx.start_iteration
    train_loader = ctx.train_loader
    train_loader_len = ctx.train_loader_len
    depth = ctx._feed_depth = resolve_feed_depth(
        config.data.loader, ctx.pipeline.device, "data.loader.device_prefetch"
    )
    # Stamped into the run summary next to the training depth; validation resolves it the same way.
    val_loader_cfg = config.validation.loader if config.validation is not None else None
    ctx._feed_depths = {
        "train": depth,
        "val": resolve_feed_depth(
            val_loader_cfg, ctx.pipeline.device, "validation.loader.device_prefetch"
        ),
    }
    if is_sanity_check and train_loader:
        if logging_service:
            logging_service.log_info(
                "🧪 SANITY CHECK MODE: Capturing exactly 1 batch and repeating it infinitely..."
            )
        single_batch = next(iter(host_batches(train_loader)))

        # 🧪 Freeze diffusion timestep:
        diff_cfg = config.training.diffusion if config.training else None
        if diff_cfg and hasattr(diff_cfg, "timesteps"):
            fixed_ts = diff_cfg.timesteps // 2
            if logging_service:
                logging_service.log_info(
                    f"🧪 SANITY CHECK MODE: Freezing diffusion timestep to {fixed_ts}."
                )

            if isinstance(single_batch, dict):
                # SSOT: "input" is the canonical batch key. A silent fallback
                # to torch.empty(1) would set batch_size=1 and apply a wrong
                # timestep tensor to whatever else is in the batch. Raise so
                # the dataloader/strategy mismatch surfaces immediately.
                # See findings booklet 2026-05-05 PI-3.
                if "input" not in single_batch:
                    raise KeyError(
                        "sanity-check mode requires 'input' in the batch dict; "
                        f"got keys {list(single_batch.keys())}"
                    )
                bs = single_batch["input"].shape[0]
                single_batch["timestep"] = torch.full((bs,), fixed_ts, dtype=torch.long)
            elif hasattr(single_batch, "input"):
                bs = single_batch.input.shape[0]
                if hasattr(single_batch, "metadata"):
                    single_batch.metadata["timestep"] = torch.full(
                        (bs,), fixed_ts, dtype=torch.long
                    )

        # Sanity check intentionally trains on one batch forever — no
        # epoch boundaries, no sampler reshuffle.
        data_iter = open_feed(cycle([single_batch]), ctx.pipeline.device, depth, owner=ctx.pipeline)
        data_epoch = -1  # disabled
    else:
        # Normal path: track which epoch the iterator belongs to so we
        # rebuild it (and call sampler.set_epoch) on each StopIteration.
        # On resume, start at the epoch implied by start_iteration so
        # DDP shuffles are consistent with where training left off.
        data_epoch = start_iteration // train_loader_len
        _set_sampler_epoch(train_loader, data_epoch)
        offset = start_iteration % train_loader_len
        skip_consumed_batches(train_loader, offset, served_batches=start_iteration)
        # Building an iterator draws a base seed from the global RNG. The uninterrupted run
        # drew it at the epoch start, before the checkpointed state; a mid-epoch resume must
        # not draw it again from the restored stream, or every later draw shifts by one.
        with torch.random.fork_rng(devices=[], enabled=offset != 0):
            data_iter = open_feed(
                served_batches(train_loader),
                ctx.pipeline.device,
                depth,
                owner=ctx.pipeline,
            )
    ctx.data_epoch = data_epoch
    ctx.data_iter = data_iter
