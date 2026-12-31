"""The volumes of a scanner's image file: a Bruker ``2dseq`` or a Philips PAR/REC.

Each volume is float32 ``(x, y, z)`` with the RAS affine of a NIfTI. No voxel is resampled.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.readers import read

_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class ImageVolume:
    name: str
    array: np.ndarray
    affine: np.ndarray


def chosen(names: Sequence[str], volumes: str | Sequence[str], where: Path) -> list[str]:
    """The ``names`` that ``data.scan_import.volumes`` selects, in file order.

    Raises:
        ValueError: ``single`` meets several volumes, or a pattern matches none.
    """
    if volumes == "all":
        return list(names)
    if volumes == "single":
        if len(names) != 1:
            raise ValueError(
                f"{where} holds {len(names)} volumes: {', '.join(names)}. Set "
                "data.scan_import.volumes (or --volumes) to 'all' or to the names to use."
            )
        return list(names)
    unmatched = [p for p in volumes if not fnmatch.filter(names, p)]
    if unmatched:
        raise ValueError(f"{where} has no volume {unmatched}; it holds: {', '.join(names)}")
    return [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in volumes)]


def _frames(
    path: Path, volumes: str | Sequence[str], array: np.ndarray, lps: Any, names: list[str]
) -> Iterator[ImageVolume]:
    """The volumes of ``(x, y, z, volume)`` under one affine."""
    if lps is None:
        raise ValueError(f"{path}: its slices share no single orientation and spacing")
    ras = _LPS_TO_RAS @ np.asarray(lps, dtype=np.float64)
    for name in chosen(names, volumes, path):
        yield ImageVolume(name, array[..., names.index(name)], ras)


def _parrec(path: Path, volumes: str | Sequence[str]) -> Iterator[ImageVolume]:
    record = read(path)
    rows = record.attrs["volumes"]  # ty: ignore[invalid-typed-dict-key]
    keys = ("contrast", "repetition", "phase", "image_type", "b_value", "label")
    varying = [k for k in keys if len(set(rows[k])) > 1]
    count = record.array.shape[-1]
    names = ["_".join(f"{k}{rows[k][v]:g}" for k in varying) or "volume" for v in range(count)]
    if len(set(names)) != count:
        names = [f"volume{v}" for v in range(count)]
    yield from _frames(path, volumes, record.array.numpy(), record.attrs["affine"], names)


def _bruker(path: Path, volumes: str | Sequence[str]) -> Iterator[ImageVolume]:
    record = read(path)
    array, groups = record.array.numpy(), list(record.attrs["frame_groups"])  # ty: ignore[invalid-typed-dict-key]
    planes = len(record.attrs["shape_on_disk"]) == 3
    if planes:
        groups = groups or [("FG_SLICE", array.shape[-1])]
        if not any(name == "FG_SLICE" for name, _ in groups):
            groups.insert(0, ("FG_SLICE", 1))
    # Frame groups run fastest first, which is Fortran order.
    sizes = [n for _, n in groups]
    array = array.reshape(*array.shape[:-1], *(sizes or [array.shape[-1]]), order="F")
    others = [(name, n) for name, n in groups if not (planes and name == "FG_SLICE")]
    if planes:
        array = np.moveaxis(array, 2 + [name for name, _ in groups].index("FG_SLICE"), 2)
    count = math.prod(array.shape[3:])
    tails = [
        np.unravel_index(v, array.shape[3:], order="F") if others else () for v in range(count)
    ]
    parts = [
        [f"{g.removeprefix('FG_').lower()}{i}" for (g, _), i in zip(others, t, strict=True)]
        for t in tails
    ]
    names = ["_".join(p) or f"volume{v}" if count > 1 else "volume" for v, p in enumerate(parts)]
    flat = array.reshape(*array.shape[:3], count, order="F")
    yield from _frames(path, volumes, flat, record.attrs["affine"], names)


#: Reader name -> the volumes of its file.
IMAGE_READERS: dict[str, Callable[[Path, str | Sequence[str]], Iterator[ImageVolume]]] = {
    "bruker_2dseq": _bruker,
    "parrec": _parrec,
}


__all__ = ["IMAGE_READERS", "ImageVolume", "chosen"]
