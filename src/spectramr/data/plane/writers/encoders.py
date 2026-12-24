"""The native encoders of the plane ``WriterService``, one per format, each a ``spectramr_io``
writer that borrows the array (no copy) and publishes atomically when the service asks.

Settings: gzip level 1 on one thread (nibabel's default level), PNG ``fast`` compression with the
``adaptive`` filter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from spectramr.data.plane._native import native
from spectramr.data.plane.writers.registry import register_writer

NIFTI_GZIP_LEVEL = 1
NIFTI_GZIP_THREADS = 1
PNG_COMPRESSION = "fast"
PNG_FILTER = "adaptive"


def _nifti(path: str, payload: Mapping[str, Any], **gzip: Any) -> None:
    native.write_nifti(
        path,
        payload["array"],
        payload["affine"],
        zooms=payload["zooms"],
        units=payload["units"],
        **payload.get("header", {}),
        **gzip,
    )


@register_writer("nifti")
def native_nifti(path: str, payload: Mapping[str, Any]) -> None:
    _nifti(path, payload)


@register_writer("nifti_gz")
def native_nifti_gz(path: str, payload: Mapping[str, Any]) -> None:
    _nifti(path, payload, gzip_level=NIFTI_GZIP_LEVEL, threads=NIFTI_GZIP_THREADS)


@register_writer("png")
def native_png(path: str, array: np.ndarray) -> None:
    native.write_png(path, np.ascontiguousarray(array), PNG_COMPRESSION, PNG_FILTER)


@register_writer("png_grid")
def native_png_grid(path: str, tensor: Any, **grid: Any) -> None:
    from spectramr.shared.utils.png_io import png_grid_pixels

    native_png(path, png_grid_pixels(tensor, **grid))


@register_writer("h5")
def native_h5(path: str, arrays: Mapping[str, np.ndarray]) -> None:
    native.write_h5(path, dict(arrays))


@register_writer("npy")
def native_npy(path: str, arrays: Mapping[str, np.ndarray]) -> None:
    if len(arrays) != 1:
        raise ValueError(f".npy holds exactly one array; got keys {sorted(arrays)}")
    [value] = arrays.values()
    native.write_npy(path, value)


@register_writer("npz")
def native_npz(path: str, arrays: Mapping[str, np.ndarray], *, compressed: bool = True) -> None:
    native.write_npz(path, dict(arrays), compressed=compressed)


__all__ = [
    "NIFTI_GZIP_LEVEL",
    "NIFTI_GZIP_THREADS",
    "PNG_COMPRESSION",
    "PNG_FILTER",
    "native_h5",
    "native_nifti",
    "native_nifti_gz",
    "native_npy",
    "native_npz",
    "native_png",
    "native_png_grid",
]
