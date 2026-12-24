"""The coil-map store (``data.coil_maps_root``) on the plane: the owner's per-file checks, once.

The item reads the ``maps`` tensor in Rust (``spectramr_io/.../datasets/coil_maps.rs``). What decides
whether a file may be served stays ``data/m4raw/coil_maps.py``'s: the path,
the absent-file refusal and ``check_map_meta`` run here once per store file at construction,
where the owner runs the meta check per item. ``coil_maps_missing: estimate`` is refused by the
shells: the estimate is ESPIRiT, which the owner runs per item.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from spectramr.data.m4raw.coil_maps import (
    calibration_tag,
    check_map_meta,
    map_path,
    read_map_meta,
)
from spectramr.data.readers.parallel_headers import map_headers

__all__ = ["calibration_stamp", "checked_store_files"]


def checked_store_files(source: Any, file_ids: Iterable[str | Path]) -> None:
    """Raise the owner's refusal for an absent or mismatched store file of any of ``file_ids``."""
    ids = [Path(str(f)).stem for f in file_ids]
    source.refuse_absent_maps(ids)
    paths = sorted({map_path(source.root, i) for i in ids})
    for path, meta in zip(paths, map_headers(read_map_meta, paths), strict=True):
        check_map_meta(path, meta, calibration=source.calibration, recipe=source.recipe)


def calibration_stamp(source: Any) -> tuple[str, str]:
    """The ``coil_maps_calibration`` stamp the owner writes beside the maps."""
    return ("coil_maps_calibration", calibration_tag(source.calibration))
