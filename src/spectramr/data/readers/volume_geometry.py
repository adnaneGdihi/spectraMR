"""Shape and place of image volumes from their headers, for every format whose reader states them."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.readers.records import Place
from spectramr.data.readers.registry import places_reader

#: A record's file or folder, and the volume of it that a DICOM record names.
VolumeKey = tuple[str, str | None]


def states_place(path: str | Path) -> bool:
    """Whether the headers of ``path`` say where its volumes lie: NIfTI, and DICOM."""
    return places_reader(path) is not None


def shape_and_affine(path: str | Path, volume: str | None = None) -> Place:
    """``(x, y, z[, channels])`` as the loader serves it, and its RAS affine.

    Raises:
        ValueError: a format without a place, no such volume, several and no name, or one that has
            no place in space.
    """
    if (places := places_reader(path)) is None:
        raise ValueError(f"{path}: its format states no place in space")
    found = places(Path(path))
    if (place := found.get(volume)) is None:
        what = f"volume {volume!r} has no place in space" if volume in found else (
            f"names no volume {volume!r}" if volume else "the record names no volume")  # fmt: skip
        raise ValueError(f"{path}: {what}; it holds {', '.join(n for n in found if n)}")
    return place


def volume_places(volumes: Iterable[VolumeKey]) -> dict[VolumeKey, Place | None]:
    """:func:`shape_and_affine` of each volume, every file or folder read once and on a few threads;
    None where the headers do not tell, so that the load raises the file's own error."""
    keys = sorted(set(volumes), key=lambda key: (key[0], key[1] or ""))

    def read(path: str) -> dict:
        try:
            places = places_reader(path)
            return {} if places is None else dict(places(Path(path)))
        except (OSError, ValueError, RuntimeError):
            return {}

    paths = list(dict.fromkeys(path for path, _ in keys))
    found = dict(zip(paths, map_headers(read, paths), strict=True))
    return {(path, volume): found[path].get(volume) for path, volume in keys}


__all__ = ["VolumeKey", "shape_and_affine", "states_place", "volume_places"]
