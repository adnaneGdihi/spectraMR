"""The extents a dataset's items will have, from the headers of their files: no voxel is read."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.readers.volume_geometry import VolumeKey, states_place, volume_places

__all__ = ["first_per_layout", "header_layouts"]


def _kspace_layout(record: dict) -> tuple[list[tuple], Any] | None:
    from spectramr.data.m4raw.reads import _read_kspace_shape

    shape = _read_kspace_shape(record["primary_path"])
    if shape is None or len(shape) < 3:
        return None
    depth = shape[0] if record.get("slice_index") is None else 1
    extents = [(shape[-2], shape[-1], depth)]
    return extents, (shape, depth)


def _image_volumes(record: dict) -> list[VolumeKey]:
    sides = (("primary_path", "volume"), ("target_path", "target_volume"))
    return [(str(record[p]), record.get(v)) for p, v in sides if record.get(p) is not None]


def _image_layout(record: dict, places: Mapping) -> tuple[list[tuple], Any] | None:
    """On-disk ``(X, Y[, Z[, C]])`` is read as ``(C, X, Y, Z)``."""
    from spectramr.data.affine_ops import axcodes
    from spectramr.data.nifti_export import zooms_from_affine

    extents, key = [], []
    sliced = record.get("slice_index") is not None
    for volume in _image_volumes(record):
        if (place := places[volume]) is None:
            return None  # the load that follows raises the file's own error
        shape, affine = place
        if not 2 + sliced <= len(shape) <= 4:
            return None
        x, y, z = (*shape, 1)[:3]
        extents.append((x, y, 1 if sliced else z))
        # A transform may reorient or resample, so its output depends on the affine too.
        zooms = tuple(round(z, 5) for z in zooms_from_affine(affine))
        key.append((shape, sliced, axcodes(affine), zooms))
    return extents, tuple(key)


def header_layouts(dataset: Any) -> list[tuple[list[tuple], Any] | None] | None:
    """Per item ``(extents, key)`` from the headers of its files: the ``(H, W, D)`` each
    file holds, and what the transform's output extent depends on; None for an item they do not tell.

    None without a one-to-one index. A dataset whose index names its files otherwise gives them in
    ``layout_records``."""
    named = getattr(dataset, "layout_records", None)
    index = getattr(dataset, "index", None) if named is None else named()
    if not isinstance(index, list) or len(index) != len(dataset):
        return None
    read = [r if isinstance(r, dict) and r.get("primary_path") is not None else None for r in index]
    paths = dict.fromkeys(str(r["primary_path"]) for r in read if r is not None)
    placed = {p for p, known in zip(paths, map_headers(states_place, paths), strict=True) if known}
    images = [r for r in read if r is not None and str(r["primary_path"]) in placed]
    places = volume_places(v for r in images for v in _image_volumes(r))

    def layout(record: dict | None) -> tuple[list[tuple], Any] | None:
        if record is None:
            return None
        if str(record["primary_path"]) in placed:
            return _image_layout(record, places)
        return _kspace_layout(record)

    return map_headers(layout, read)


def first_per_layout(keys: list[Any]) -> dict[Any, int]:
    """The first item of each distinct layout key; an item whose key is None is left out."""
    first: dict[Any, int] = {}
    for i, key in enumerate(keys):
        if key is not None:
            first.setdefault(key, i)
    return first
