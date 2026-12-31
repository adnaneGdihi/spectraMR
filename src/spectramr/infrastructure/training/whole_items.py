"""Validation of an arm that reads the images of a scan together: they stay in one batch, as rows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.joint_images_rule import joint_images_of
from spectramr.core.metrics.saturation_regions import SATURATION_METRICS
from spectramr.core.volume_layout import fold_depth_into_batch
from spectramr.data.batch_types import TrainingBatch
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

__all__ = ["IMAGE_INDEX", "images_as_rows", "reads_whole_scans"]

#: The place of a row in its scan, on every batch :func:`images_as_rows` made.
IMAGE_INDEX = "image_index"


def reads_whole_scans(config: Any) -> bool:
    """A 2-D arm whose model joins the images of a scan, or which a metric scores by them together."""
    if resolve_model_spatial_dims(config.model) == 3:
        return False
    if joint_images_of(config.model) is not None:
        return True
    scored = None if config.validation is None else config.validation.scoring.compute
    names = scored or config.metrics.compute or ()
    return not SATURATION_METRICS.isdisjoint(names)


def _rows(value: Any, items: int, images: int) -> Any:
    """``value`` with a row per image: a 5-D tensor folded, any other one per item repeated."""
    if isinstance(value, torch.Tensor):
        if value.ndim == 5 and value.shape[::4] == (items, images):
            return fold_depth_into_batch(value)[0][0]
        if value.ndim and value.shape[0] == items:
            return value.repeat_interleave(images, 0)
    elif isinstance(value, (list, tuple)) and len(value) == items:
        return type(value)(v for v in value for _ in range(images))
    return value


def images_as_rows(batches: Iterable[Any]) -> Iterator[Any]:
    """``batches`` whose volumes ``[B, C, H, W, I]`` became ``[B I, C, H, W]``, the images of an item
    adjacent; a batch without a depth axis passes unchanged."""
    for batch in batches:
        given = batch.input if isinstance(batch, TrainingBatch) else batch["input"]
        if given.ndim != 5:
            yield batch
            continue
        items, images = given.shape[0], given.shape[-1]
        index = torch.arange(images).repeat(items)
        named = batch.metadata if isinstance(batch, TrainingBatch) else batch
        rows = {k: _rows(v, items, images) for k, v in named.items()}
        rows |= {IMAGE_INDEX: index, "slice_index": index}  # the row files name a row by the latter
        if not isinstance(batch, TrainingBatch):
            yield rows
            continue
        own = {
            k: _rows(getattr(batch, k), items, images)
            for k in ("input", "target", "mask", "coil_maps")
        }
        yield replace(batch, **own, metadata=rows)
