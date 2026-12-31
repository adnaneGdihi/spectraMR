"""A DICOM file or folder as the volumes it holds: names, geometry, timing and files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.core.native_extension import extension_submodule
from spectramr.data.readers.native_support import _call, _native
from spectramr.data.readers.records import Place


@dataclass(frozen=True)
class DicomSource:
    """Where one volume lies and how it was acquired: what a DICOM output takes over from its input.
    ``file`` alone leads to who the patient is."""

    shape: tuple[int, ...]  # (x, y, z), as ``dataset_type: dicom`` serves it
    affine: np.ndarray  # of that array to RAS mm: the affine of the item
    acquisition: dict[str, Any] = field(default_factory=dict)
    file: Path | None = field(default=None, repr=False)  # one file of the volume


def list_dicom_volumes(path: str | Path) -> list[dict[str, Any]]:
    """One record per volume, from the headers: its ``name`` (the ``Selector.key`` that reads it),
    ``shape``, ``affine``, ``file``, echo, inversion and repetition time, b-value, ..."""
    return _call(_native().list_dicom, Path(path))


def dicom_files(path: str | Path) -> list[Path]:
    """The files a read of ``path`` opens: every one in a folder but a DICOMDIR, or the file itself."""
    path = Path(path)
    if not path.is_dir():
        return [path]
    library = extension_submodule("DICOM folders", "read", ("dicom_files",))
    return [Path(p) for p in _call(library.dicom_files, path)]


def dicom_sources(path: str | Path) -> dict[str, DicomSource | None]:
    """Every volume of ``path`` by name, from one pass over its headers; None for one without a place
    in space, such as a scout of several directions."""
    return {
        v["name"]: None
        if v["affine"] is None
        else DicomSource(tuple(v["shape"][::-1]), v["affine"], v["acquisition"], v["file"])
        for v in list_dicom_volumes(path)
    }


def dicom_places(path: Path) -> dict[str | None, Place | None]:
    """Shape and affine of every volume of ``path``; of an only one also under no name."""
    places: dict[str | None, Place | None] = {
        n: None if v is None else (v.shape, v.affine) for n, v in dicom_sources(path).items()
    }
    return places | ({None: next(iter(places.values()))} if len(places) == 1 else {})


__all__ = ["DicomSource", "dicom_files", "dicom_places", "dicom_sources", "list_dicom_volumes"]
