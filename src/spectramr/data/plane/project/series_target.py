"""What a step that changes the volumes of a series does with the ``target`` series beside it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from spectramr.data.plane.project.volume_frame import spatial
from spectramr.data.plane.project.volume_step import VolumeItem

__all__ = ["check_reference", "follow", "series_of", "target_mode"]


def series_of(item: VolumeItem, name: str) -> Any:
    """Image ``name`` as real ``(N, X, Y, Z)``; its channels are the volumes of a series."""
    data = item.image(name).data
    if data.shape[0] < 2 or data.is_complex():
        raise ValueError(
            f"{item.user}: {name!r} has shape {tuple(data.shape)}, {data.dtype}; it needs a real "
            "series, one volume per channel"
        )
    return data.float()


def target_mode(item: VolumeItem, image: str, declared: str | None) -> str:
    """``declared``, or ``keep`` when no choice is needed. A ``target`` with the volumes of
    ``image`` and no declared choice is refused: the two would no longer match volume by volume."""
    if image == "target" or "target" not in item.images:
        return "keep"
    n = item.image(image).data.shape[0]
    same = item.image("target", label=True).data.shape[0] == n
    if declared is None and same:
        raise ValueError(
            f"{item.user}: 'target' holds {n} volumes as {image!r} does; say in `target` what "
            "happens to it (follow, or keep to leave it as it is)"
        )
    if declared == "follow":
        if not same:
            raise ValueError(
                f"{item.user}: 'target' cannot follow {image!r}: it has another number of volumes"
            )
        item.same_grid("target", image)
    return declared or "keep"


def follow(item: VolumeItem, image: str, matrices: Sequence[Any], interpolation: str) -> None:
    """Every volume of ``target`` moved as the same volume of ``image`` was."""
    lib, grid = spatial(item.user), item.grid(image)
    moved = [
        lib.resample_to(v, grid, grid, m, interpolation=interpolation)
        for v, m in zip(series_of(item, "target"), matrices, strict=True)
    ]
    item.write("target", torch.stack(moved))


def check_reference(item: VolumeItem, name: str, reference: int | None) -> None:
    """Refuse a reference volume that the series ``name`` does not have."""
    n = len(series_of(item, name))
    if reference is not None and reference >= n:
        raise ValueError(f"{item.user}: reference {reference}, but {name!r} has {n} volumes")
