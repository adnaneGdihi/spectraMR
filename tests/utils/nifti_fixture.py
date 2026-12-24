"""NIfTI fixtures and read-backs for the tests, through spectramr_io (no nibabel).

The names follow the nibabel calls the fixtures used to make, so a test reads ``nii.save(nii.Nifti1Image(a, aff), p)``.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

spectramr_io = pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")


class _Header:
    """The two header reads the tests make."""

    def __init__(self, meta: dict) -> None:
        self._meta = meta

    def get_zooms(self) -> tuple[float, ...]:
        return tuple(np.float32(z) for z in self._meta["spacing"])

    def get_data_dtype(self) -> np.dtype:
        return np.dtype(self._meta["disk_dtype"])


class _WriteHeader:
    """The one header write the fixtures make before saving."""

    def __init__(self, image: Nifti1Image) -> None:
        self._image = image

    def set_zooms(self, zooms) -> None:
        self._image.zooms = tuple(float(z) for z in zooms)

    def set_slope_inter(self, slope, inter=0.0) -> None:
        self._image.slope_inter = (float(slope), float(inter))


class Nifti1Image:
    """An array and an affine, written by ``save``; the object ``load`` returns carries the header reads."""

    pair = False

    def __init__(self, array, affine=None, header=None, *, meta: dict | None = None) -> None:
        if header is not None:
            raise TypeError(
                "a custom header needs the nibabel oracle (tests/utils/nibabel_oracle.py)"
            )
        self._array = np.asanyarray(array)
        self._affine = np.eye(4) if affine is None else np.asarray(affine, dtype=np.float64)
        self._meta = meta
        self.zooms: tuple[float, ...] | None = None
        self.slope_inter: tuple[float, float] | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._array.shape)

    @property
    def affine(self) -> np.ndarray:
        return self._affine

    @property
    def dataobj(self) -> np.ndarray:
        return self._array

    @property
    def header(self) -> _Header | _WriteHeader:
        return _WriteHeader(self) if self._meta is None else _Header(self._meta)

    def get_fdata(self, dtype=np.float64) -> np.ndarray:
        return np.asarray(self._array, dtype=dtype)

    def get_data_dtype(self) -> np.dtype:
        return self.header.get_data_dtype()

    def to_filename(self, path) -> None:
        save(self, path)


class Nifti1Pair(Nifti1Image):
    """The ``.hdr`` + ``.img`` pair."""

    pair = True


def _stamp_scaling(path: Path, slope: float, inter: float) -> None:
    """Set scl_slope/scl_inter in the written header, the bytes nibabel's ``set_slope_inter`` leaves for stored data."""
    raw = path.read_bytes()
    gz = raw[:2] == b"\x1f\x8b"
    body = bytearray(gzip.decompress(raw) if gz else raw)
    body[112:116] = struct.pack("<f", slope)
    body[116:120] = struct.pack("<f", inter)
    path.write_bytes(gzip.compress(bytes(body), 6) if gz else bytes(body))


def save(image: Nifti1Image, path: str | Path) -> None:
    """Write ``image`` as ``.nii``, ``.nii.gz`` (gzip) or, for a pair, ``.hdr``/``.img``."""
    name = str(path)
    spectramr_io.write_nifti(
        name,
        np.ascontiguousarray(image.dataobj),
        image.affine,
        zooms=image.zooms,
        gzip_level=6 if name.lower().endswith(".gz") else None,
        pair=image.pair,
    )
    if image.slope_inter is not None:
        _stamp_scaling(Path(name), *image.slope_inter)


def load(path: str | Path) -> Nifti1Image:
    """The volume as stored, with the scaling applied, its affine and the header reads."""
    array, meta = spectramr_io.read_nifti(str(path))
    return Nifti1Image(array, meta["affine"], meta=meta)


def save_nifti(path: str | Path, array, affine=None) -> None:
    """Write ``array`` with ``affine`` (identity by default)."""
    save(Nifti1Image(array, affine), path)
