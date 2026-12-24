"""How one inferred batch reaches the model: the folded volume feed, its row chunks, scale and id."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch

from spectramr.core.volume_layout import VolumeFeed, fold_depth_into_batch, volume_feed
from spectramr.data.file_identity import require_file_id
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec


def single(value: Any) -> Any:
    """The one item of a batch-of-one field: a list, a tensor or a scalar."""
    if isinstance(value, (list, tuple)):
        return value[0]
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item()
    return value


def _is_volume_field(value: Any, plane: tuple[int, ...], depth: int) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.ndim == 5
        and tuple(value.shape[-3:-1]) == plane
        and value.shape[-1] == depth
    )


def model_feed(
    batch: Mapping[str, Any], patch_size: Sequence[int] | str
) -> tuple[Mapping[str, Any], list[int], VolumeFeed]:
    """The batch as the model takes it, the slice index of each output plane, and the feed.

    A per-slice record (the m4raw route) is 2-D data and passes unchanged. A ``(1, C, H, W, D)``
    volume (the kspace route) follows :func:`volume_feed`: under a 2-D ``patch_size`` every 5-D
    field on the input's grid (mask, measured k-space, coil maps) is folded to ``D`` rows and
    every other one-sample tensor (``kspace_scale``) is broadcast to them, so one forward serves
    the volume; each row carries its ``slice_index`` and ``file_id``. Under a 3-D one the volume
    goes whole, also when the patch is smaller (infer does not tile). Views only, no host sync.
    """
    slice_index = batch.get("slice_index")
    if slice_index is not None:
        return batch, [int(single(slice_index))], volume_feed(2, patch_size)
    x = batch["input"]
    if x.ndim != 5 or x.shape[0] != 1:
        raise ValueError(
            f"The route served input {tuple(x.shape)} without a slice_index: neither a per-slice "
            "record nor one (1, C, H, W, D) volume."
        )
    plane, depth = tuple(x.shape[-3:-1]), int(x.shape[-1])
    if volume_feed(3, patch_size, tuple(x.shape[-3:])) is not VolumeFeed.SLICES:
        # Infer does not tile: a volume larger than its 3-D patch is fed whole, as validation does.
        return batch, list(range(depth)), VolumeFeed.WHOLE
    item: dict[str, Any] = {}
    for key, value in batch.items():
        if _is_volume_field(value, plane, depth):
            item[key] = fold_depth_into_batch(value)[0][0]
        elif isinstance(value, torch.Tensor) and 1 <= value.ndim < 5 and value.shape[0] == 1:
            item[key] = value.expand(depth, *value.shape[1:])
        else:
            item[key] = value
    # One key per row: a strategy that seeds per slice (diffusion draw_keys) reads both.
    item["slice_index"] = torch.arange(depth)
    file_id = batch.get("file_id")
    if isinstance(file_id, list | tuple) and len(file_id) == 1:
        item["file_id"] = list(file_id) * depth
    return item, list(range(depth)), VolumeFeed.SLICES


def row_chunks(
    item: Mapping[str, Any], planes: list[int], feed: VolumeFeed, chunk: int | None
) -> Iterator[tuple[Mapping[str, Any], list[int]]]:
    """``(item, planes)`` per forward: a sliced volume in runs of ``chunk`` rows, else whole.

    Every row-batched field (``model_feed`` folds or broadcasts them to one row per plane, and
    gives ``file_id`` one entry per row) is cut with the input; the rest rides along. Views only.
    """
    n = len(planes)
    if feed is not VolumeFeed.SLICES or chunk is None or n <= chunk:
        yield item, planes
        return

    def _per_row(v: Any) -> bool:
        if isinstance(v, torch.Tensor):
            return bool(v.ndim) and v.shape[0] == n
        return isinstance(v, list) and len(v) == n

    for start in range(0, n, chunk):
        stop = start + chunk
        rows = {k: v[start:stop] if _per_row(v) else v for k, v in item.items()}
        yield rows, planes[start:stop]


def batch_scale(batch: Mapping[str, Any], spec: KSpaceNormalizationSpec):
    """``[B, 1, 1, 1]`` scale the loader divided by (on the fed batch's device), or ``None``."""
    if not spec.enabled:
        return None
    scale = batch.get("kspace_scale")
    if scale is None:
        raise ValueError(
            "data.processing declares k-space normalization, but the batch carries no "
            "kspace_scale to invert it with."
        )
    return scale.reshape(-1, 1, 1, 1)


def volume_id(batch: Any, *, gated: bool, dataset: str) -> str:
    """The batch's ``file_id``; on the gated route a missing one is refused, naming the dataset."""
    raw = batch.get("file_id")
    if gated:
        element = {"file_id": None if raw is None else single(raw)}
        element["source_path"] = single(batch["source_path"]) if "source_path" in batch else None
        return require_file_id(element, dataset=dataset, where="OOD-gate volume scoring")
    return str(single(batch["file_id"]))


__all__ = ["batch_scale", "model_feed", "row_chunks", "single", "volume_id"]
