"""Header-only reads: what a file stores, without decoding a voxel.

``formats.py`` registers :func:`nifti_header` and :func:`hdf5_headers` as the header paths of
``registry.read_headers``; ``containers.py`` calls the HDF5 probes here. Each function calls one
``spectramr_io`` reader; a format with no header path raises, naming it. :data:`HEADER_SYMBOLS`
lists the extension functions, checked at import.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.readers import native
from spectramr.data.readers.records import ArrayHeader, ReadAttrs


def nifti_attrs(path: Path) -> ReadAttrs:
    """The attributes ``read`` gives a NIfTI file, without its voxels."""
    return native._attrs(native._call(native._native().read_nifti_header, path), "nifti")


def nifti_header(path: Path) -> tuple[ArrayHeader, ...]:
    """The one stored volume of a ``.nii``, ``.nii.gz`` or a pair's ``.hdr``."""
    attrs = nifti_attrs(path)
    return (
        ArrayHeader(
            key=None,
            shape=tuple(int(n) for n in attrs["shape_on_disk"]),
            dtype=np.dtype(attrs["disk_dtype"]),
            affine=np.asarray(attrs["affine"], dtype=np.float64),
            zooms=tuple(float(z) for z in attrs["spacing"]),
            scl_slope=float(attrs["scl_slope"]),
            scl_inter=float(attrs["scl_inter"]),
        ),
    )


def hdf5_rows(
    path: Path, group: str = "/"
) -> list[tuple[str, str, tuple[int, ...], np.dtype | None]]:
    """``(name, kind, shape, dtype)`` under ``group``, in h5py's iteration order; no handle kept."""
    return native._call(native._native().hdf5_members, path, group)


def hdf5_walk(
    path: Path,
) -> tuple[
    list[tuple[str, str, tuple[int, ...], np.dtype | None]],
    list[tuple[str, str, str | None, str | None]],
]:
    """The tree under the root, in h5py's ``visit`` order (by name at every level).

    Members are what hard links reach, each object once, as ``(full name, kind, shape, dtype)``;
    the soft and external links ``visit`` skips are ``(full name, kind, target, file)``.
    """
    members: list[tuple[str, str, tuple[int, ...], np.dtype | None]] = []
    links: list[tuple[str, str, str | None, str | None]] = []
    seen: set[int] = set()

    def walk(prefix: str) -> None:
        group = prefix or "/"
        hard: dict[str, int] = {}
        for link in native._call(native._native().hdf5_links, path, group):
            if link["kind"] == "hard":
                hard[link["name"]] = link["address"]
            else:
                full = prefix + link["name"]
                links.append((full, link["kind"], link["target"], link["file"]))
        rows = {row[0]: row for row in hdf5_rows(path, group)}
        for name in sorted(hard, key=str.encode):
            # A committed datatype has no row; a repeated address is an alias or a cycle.
            if name not in rows or hard[name] in seen:
                continue
            seen.add(hard[name])
            _, kind, shape, dtype = rows[name]
            members.append((prefix + name, kind, tuple(shape), dtype))
            if kind == "group":
                walk(f"{prefix}{name}/")

    walk("")
    return members, sorted(links)


def hdf5_headers(path: Path) -> tuple[ArrayHeader, ...]:
    """Every dataset by full name, as h5py's ``visititems`` lists them.

    ``dtype`` is None for a type numpy has no plain spelling of (an ISMRMRD acquisition table).
    """
    return tuple(
        ArrayHeader(key=name, shape=shape, dtype=dtype)
        for name, kind, shape, dtype in hdf5_walk(path)[0]
        if kind == "dataset"
    )


def read_dicom_elements(
    path: str | Path, names: Sequence[str], *, force: bool = False
) -> dict[str, Any]:
    """``{name: value}`` of the elements named by keyword or ``"(gggg,eeee)"``, no pixel read.

    Values are plain (``float``, ``int``, stripped ``str``, a list for several values, None when
    absent or empty); sequences and binary VRs are refused by name. A Part 10 file (preamble and
    ``DICM``) unless ``force``, which also takes a file without them.
    """
    return native._call(native._native().dicom_elements, Path(path), list(names), force)


def mat_variables(path: str | Path) -> list[tuple[str, tuple[int, ...], str]]:
    """``scipy.io.whosmat(path)`` of a v5 or v7.3 ``.mat``: ``(name, shape, class)`` in file order."""
    return [(n, tuple(s), c) for n, s, c in native._call(native._native().list_mat, Path(path))]


def twix_header(path: str | Path) -> dict[str, Any]:
    """The imaging measurement's protocol header (version, coils, matrix, TE/TR, flip), no k-space read."""
    return native._call(native._native().read_twix_header, Path(path))


#: Extension functions the header paths call.
HEADER_SYMBOLS: tuple[str, ...] = (
    "hdf5_attrs",
    "hdf5_close_all",
    "hdf5_contains",
    "hdf5_info",
    "hdf5_links",
    "hdf5_members",
    "hdf5_records",
    "hdf5_string",
    "dicom_elements",
    "list_h5_keys",
    "list_mat",
    "npz_members",
    "read_nifti_header",
    "read_twix_header",
    "resolve_h5_key",
)


__all__ = [
    "HEADER_SYMBOLS",
    "hdf5_headers",
    "hdf5_rows",
    "hdf5_walk",
    "mat_variables",
    "nifti_header",
    "read_dicom_elements",
    "twix_header",
]
