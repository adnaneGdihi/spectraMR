"""When each slice of a functional volume was acquired: the BIDS sidecar or the NIfTI header."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.core.native_extension import extension_submodule
from spectramr.data.readers.headers import nifti_attrs
from spectramr.data.reference_volume import sidecar_path_for

__all__ = ["SOURCES", "SliceTimes", "read_slice_times", "sidecar_slice_times"]

SOURCES = ("sidecar", "header")
_USER = "slice_timing_correction"


@dataclass(frozen=True)
class SliceTimes:
    """``seconds`` after the start of the volume, along voxel ``axis``; ``tr_s`` when the file
    states it."""

    seconds: tuple[float, ...]
    axis: int
    tr_s: float | None

    @property
    def middle_s(self) -> float:
        """The reference time when none is declared: midway between the first and the last slice,
        where the largest shift is smallest."""
        return (min(self.seconds) + max(self.seconds)) / 2


@functools.lru_cache(maxsize=4096)
def read_slice_times(path: str, source: str, axis: int | None) -> SliceTimes:
    """The slice times of the image at ``path``; ``axis`` is the declared slice axis, if any."""
    if source not in SOURCES:
        raise ValueError(f"{_USER}: times must be one of {SOURCES}, got {source!r}")
    return _sidecar(Path(path), axis) if source == "sidecar" else _header(Path(path), axis)


def sidecar_slice_times(doc: Mapping[str, Any], axis: int | None, where: Any) -> SliceTimes:
    """The slice times of a parsed BIDS sidecar, which refusals call ``where``. BIDS lists them from
    the far end when ``SliceEncodingDirection`` ends in ``-``; here they follow the voxel axis."""
    if "SliceTiming" not in doc:
        raise ValueError(f"{_USER}: {where} holds no SliceTiming")
    way = doc.get("SliceEncodingDirection", "k")  # BIDS: k when absent
    if way not in ("i", "j", "k", "i-", "j-", "k-"):
        raise ValueError(f"{_USER}: {where} has SliceEncodingDirection {way!r}")
    along = "ijk".index(way[0])
    if axis not in (None, along):
        raise ValueError(f"{_USER}: slice_axis {axis} contradicts {where}, which says {way!r}")
    seconds = tuple(float(t) for t in doc["SliceTiming"])
    if not seconds or not all(math.isfinite(t) and t >= 0 for t in seconds):
        raise ValueError(f"{_USER}: {where} holds SliceTiming that is not seconds >= 0")
    tr = doc.get("RepetitionTime")
    return SliceTimes(
        seconds[::-1] if way.endswith("-") else seconds, along, None if tr is None else float(tr)
    )


def _sidecar(path: Path, axis: int | None) -> SliceTimes:
    beside = sidecar_path_for(path)
    if not beside.is_file():
        raise FileNotFoundError(
            f"{_USER}: no {beside.name} beside {path} (data.staging copies the images alone: turn "
            "it off, or use times: header)"
        )
    return sidecar_slice_times(json.loads(beside.read_text(encoding="utf-8")), axis, beside)


def header_slice_times(
    read: Callable[..., Any], meta: Mapping[str, Any], shape: Any, axis: int | None, where: Any
) -> SliceTimes:
    """The slice times a NIfTI header states, which refusals call ``where``; ``read`` is the library's
    ``slice_times_from_header``. The slice axis the header names is taken, else ``axis``."""
    try:
        seconds = read(meta, shape, slice_axis=axis)
    except ValueError as why:
        raise ValueError(f"{_USER}: {where}: {why}") from None
    named = meta["dim_info"][2]
    along = axis if named is None else int(named)
    if along is None:
        raise ValueError(f"{_USER}: {where} names no slice axis; give slice_axis")
    if not all(math.isfinite(t) for t in seconds):
        raise ValueError(f"{_USER}: {where} holds slice times that are not finite")
    return SliceTimes(tuple(float(t) for t in seconds), along, None)


def _header(path: Path, axis: int | None) -> SliceTimes:
    meta = nifti_attrs(path)
    read = extension_submodule(_USER, "fmri", ("slice_times_from_header",)).slice_times_from_header
    return header_slice_times(read, meta, meta["shape_on_disk"], axis, path)
