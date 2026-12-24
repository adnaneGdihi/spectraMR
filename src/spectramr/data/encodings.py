"""On-disk encodings: NIfTI scl_slope/scl_inter scaling, storage dtypes and the NIfTI reader."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.enums import DiskDtype

NUMPY_DTYPES: dict[DiskDtype, np.dtype] = {
    DiskDtype.INT16: np.dtype("int16"),
    DiskDtype.UINT16: np.dtype("uint16"),
    DiskDtype.FLOAT16: np.dtype("float16"),
    DiskDtype.FLOAT32: np.dtype("float32"),
    DiskDtype.FLOAT64: np.dtype("float64"),
}


def parse_disk_dtype(dtype: DiskDtype | str) -> DiskDtype:
    try:
        return DiskDtype(dtype)
    except ValueError:
        raise ValueError(
            f"unsupported on-disk dtype {dtype!r}; use one of {list(DiskDtype)}"
        ) from None


def encode(array: np.ndarray, dtype: DiskDtype | str) -> tuple[np.ndarray, float, float]:
    """Return ``(stored, scl_slope, scl_inter)`` with ``array ~= stored * slope + inter``."""
    kind = parse_disk_dtype(dtype)
    target = NUMPY_DTYPES[kind]
    if np.iscomplexobj(array):
        raise ValueError("complex data has no scalar on-disk encoding; convert its layout first")
    if not np.isfinite(array).all():
        raise ValueError("cannot encode non-finite values")
    if target.kind == "f":
        with np.errstate(over="ignore"):
            stored = array.astype(target)
        if not np.isfinite(stored).all():
            raise ValueError(f"values overflow {kind.value}")
        return stored, 1.0, 0.0
    info = np.iinfo(target)
    lo, hi = float(array.min()), float(array.max())
    if hi == lo:
        return np.zeros(array.shape, target), 1.0, lo
    slope = (hi - lo) / (info.max - info.min)
    inter = lo - info.min * slope
    stored = np.rint((array - inter) / slope).clip(info.min, info.max).astype(target)
    return stored, slope, inter


def decode(stored: np.ndarray, slope: float = 1.0, inter: float = 0.0) -> np.ndarray:
    """Invert ``encode``; a zero or NaN slope means unscaled, as in the NIfTI standard."""
    if math.isnan(slope) or slope == 0.0:
        slope = 1.0
    if math.isnan(inter):
        inter = 0.0
    if slope == 1.0 and inter == 0.0:
        return stored
    scaled = stored.astype(np.float64)
    scaled *= slope
    scaled += inter
    return scaled.astype(np.float32)


def _to_channels_first(data: np.ndarray) -> np.ndarray:
    if data.ndim == 2:
        return data[None, ..., None]
    if data.ndim == 3:
        return data[None]
    if data.ndim == 4:  # (X, Y, Z, C)
        return data.transpose(3, 0, 1, 2)
    if data.ndim == 5 and data.shape[-2] == 1:  # (X, Y, Z, 1, C)
        return data[..., 0, :].transpose(3, 0, 1, 2)
    raise ValueError(f"cannot read a {data.ndim}-D array with shape {data.shape} as (C,X,Y,Z)")


def nifti_voxels(img: Any, index: tuple | None = None) -> tuple[np.ndarray, float, float, bool]:
    """``(array, slope, inter, scaled)``: stored values, or float32 ``stored * slope + inter``.

    ``index`` is applied to the nibabel proxy, which decodes only the bytes it covers.
    """
    proxy = img.dataobj
    slope = float(getattr(proxy, "slope", 1.0))
    inter = float(getattr(proxy, "inter", 0.0))
    # nibabel's proxy already maps an absent (0 / NaN) slope to 1, as ``decode`` does.
    scaled = (slope, inter) != (1.0, 0.0)
    if not scaled:
        array = np.asarray(proxy[index]) if index else np.asarray(proxy.get_unscaled())
    elif index:
        # nibabel scales the slice in float64, which is what ``decode`` does before its cast.
        array = np.asarray(proxy[index], dtype=np.float64).astype(np.float32)
    else:
        array = decode(np.asarray(proxy.get_unscaled()), slope, inter)
    return array, slope, inter, scaled


def read_nifti(path: str | Path) -> tuple[torch.Tensor, np.ndarray]:
    """Read a NIfTI file as a ``(C, X, Y, Z)`` tensor in its stored dtype plus a float64 affine."""
    from spectramr.data.readers import read

    record = read(Path(path))
    data = record.array.numpy()
    if data.dtype == np.uint16:
        data = data.astype(np.int32)
    elif data.dtype == np.uint32:
        data = data.astype(np.int64)
    tensor = torch.as_tensor(np.ascontiguousarray(_to_channels_first(data)))
    return tensor, np.asarray(record.attrs["affine"], dtype=np.float64)


def write_nifti(tensor: torch.Tensor, affine: np.ndarray, path: str | Path) -> None:
    """Write a ``(C, X, Y, Z)`` tensor as torchio does (multi-channel as vector), natively."""
    from spectramr.data.plane.writers.service import WRITER

    WRITER.write_channel_volume(path, tensor.detach().cpu().numpy(), affine)


def read_nifti_geometry(path: str | Path) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """``(C, X, Y, Z)`` shape and affine from the header alone, without reading the voxels."""
    from spectramr.data.readers import read_headers

    header = read_headers(path)[0]
    s = tuple(int(n) for n in header.shape)
    if len(s) == 2:
        shape = (1, s[0], s[1], 1)
    elif len(s) == 3:
        shape = (1, *s)
    elif len(s) == 4:
        shape = (s[3], *s[:3])
    elif len(s) == 5 and s[3] == 1:
        shape = (s[4], *s[:3])
    else:
        raise ValueError(f"cannot read shape {s} as (C,X,Y,Z)")
    return shape, np.asarray(header.affine, dtype=np.float64)
