"""The loader-facing build phases of the data pipeline director: validation shape and train route."""

from __future__ import annotations

import logging
from dataclasses import replace

from spectramr.core.seed_streams import SAMPLER_KIND_VOLUME, SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.directors.build_support import (
    _Build,
    _slice_records_fill_patch,
)
from spectramr.infrastructure.builders.directors.validation_subset import strided_validation_subset
from spectramr.infrastructure.builders.directors.volume_sampling import _build_slice_sampler

logger = logging.getLogger(__name__)


def shape_validation(director, build: _Build, val_ds, val_batch_size: int | None):
    """The validation batch size and the strided subset of a capped validation set."""
    director.sampler_overrides = build.plan.sampler_overrides
    if director.sampler_overrides:
        logger.warning(
            "[DataPipelineDirector] data.modes.train.sampler replaces explicit "
            "data.sampling values (block-level precedence, data_rules.derived_modes): %s",
            director.sampler_overrides,
        )
    _val_batch_size = (
        val_batch_size if val_batch_size is not None else build.data_config.loader.batch_size
    )

    # When validation is capped (num_validation_batches / num_samples), spread
    # the kept samples across the whole set so the val loop stops grading the
    # first N adjacent (background) slices of one volume — the empty-target-mask
    # warning in the tissue-seg metrics (#171). Single choke point: applies to
    # every branch-specific val loader built below. No-op when uncapped.
    if val_ds is not None:
        val_ds = strided_validation_subset(
            val_ds, getattr(director._config, "validation", None), _val_batch_size
        )
    return val_ds, _val_batch_size


def resolve_queue_config(director, data_config):
    """The patch queue's knobs for this build (``None`` is the caller's: the plain route has none)."""
    from spectramr.data.builders.queue_config import TorchIOQueueConfig

    return replace(
        TorchIOQueueConfig.from_training_config(
            data_config, patch_size=director.patch_plan.loader_patch
        ),
        pads_smaller_slices=director.patch_plan.pads_smaller_slices,
    )


def train_route_and_request(director, build: _Build, train_ds):
    """The train route and the resolved knobs its source builds the loader from."""
    from spectramr.data.builders.train_route import TrainLoaderRequest, train_route

    config, data_config, plan = build.config, build.data_config, build.plan
    # Dict datasets (``mrixfields``, ``flow_synthetic``) and whole ``npy_slice`` slices take
    # the registry's plain loader; everything else is the patch queue unless the queue
    # would only re-serve whole slices.
    _plain = plan.plain_loader
    # Built only off the plain route: the plain datasets never read queue settings.
    queue_config = None if _plain else resolve_queue_config(director, data_config)
    route = train_route(
        plain_loader=_plain,
        full_slice=queue_config is not None
        and (
            queue_config.sampler_type == "full"
            or _slice_records_fill_patch(data_config, train_ds, queue_config)
        ),
    )
    return route, TrainLoaderRequest(
        config=config,
        data_config=data_config,
        dataset=train_ds,
        loader_patch=director.patch_plan.loader_patch,
        num_workers=plan.train.workers,
        pin_memory=plan.pin_memory,
        persistent=plan.persistent_train,
        prefetch=plan.prefetch_factor,
        shuffle=plan.sampler_shuffle,
        group_sampler=director.group_sampler,
        slice_sampler=lambda: _build_slice_sampler(
            train_ds,
            seed=SeedPlan.for_data(director._config).stream(
                SeedStream.SAMPLER_ORDER, SAMPLER_KIND_VOLUME
            ),
            expects_volume_order=plan.volume_ordered,
        ),
        queue_config=queue_config,
    )
