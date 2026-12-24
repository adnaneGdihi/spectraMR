"""The shared half of the native readers: the extension handle, the call guard and the record."""

from __future__ import annotations

import errno
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from spectramr.core import native_extension
from spectramr.data.readers import native_attrs
from spectramr.data.readers.registry import RawRecord, ReadAttrs, Selector, as_tensor

#: ``torch_dtype`` strings of 16-bit floats the ``.pt`` reader returns as raw bits.
_RAW16 = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _native() -> Any:
    return native_extension.extension_for("the file readers")


def _call(fn: Callable[..., Any], path: Path, *args: Any) -> Any:
    """Call a native reader; a missing path raises ``FileNotFoundError``, as the libraries do."""
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    return fn(str(path), *args)


def _index(selector: Selector) -> tuple | None:
    return selector.index or None


def _attrs(meta: dict[str, Any], source_format: str) -> ReadAttrs:
    attrs = native_attrs.checked(source_format, meta)
    attrs["source_format"] = source_format
    # The reader lists every MR parameter it looks for; a record keeps the ones the file declares.
    acquisition = {k: v for k, v in meta.get("acquisition", {}).items() if v is not None}
    if acquisition:
        attrs["acquisition"] = acquisition
    else:
        attrs.pop("acquisition", None)
    if isinstance(attrs.get("disk_dtype"), str):
        attrs["disk_dtype"] = np.dtype(attrs["disk_dtype"])
    if source_format == "nifti":
        # nibabel reports the effective scaling: a zero, NaN or infinite slope means "unscaled".
        slope, inter = attrs.get("scl_slope"), attrs.get("scl_inter")
        if slope is None or not math.isfinite(slope) or slope == 0.0:
            attrs["scl_slope"], attrs["scl_inter"] = 1.0, 0.0
        elif inter is None or not math.isfinite(inter):
            attrs["scl_inter"] = 0.0
    return ReadAttrs(**attrs)


def _record(fmt: str, array: Any, meta: dict[str, Any], out: Tensor | None) -> RawRecord:
    """A record whose array is ``out`` (filled in place by the ``_into`` shim) or a fresh tensor."""
    return RawRecord(array=out if out is not None else as_tensor(array), attrs=_attrs(meta, fmt))


def _decode(
    path: Path, out: Tensor | np.ndarray | None, read: Callable[..., Any],
    into: Callable[..., Any], *args: Any,
) -> tuple[Any, dict[str, Any]]:
    """``(array, meta)`` from ``read``, or ``(None, meta)`` once ``into`` has filled ``out``."""
    if out is None:
        return _call(read, path, *args)
    buf = out.numpy() if isinstance(out, Tensor) else out
    return None, _call(into, path, buf, *args)


def _file_order(index: tuple | None) -> tuple | None:
    """``index`` on the z-first array as the native reader's index on the file's x-first axes."""
    if index is None:
        return None
    # NumPy fills a short index with trailing axes, which are the leading axes of the file.
    full = index if any(i is Ellipsis for i in index) else (*index, Ellipsis)
    return full[::-1]


def _axis_order(meta: dict[str, Any]) -> str:
    """One letter per axis of the z-first array: ``zyx``, ``yx``, and ``?`` for an axis that is
    not spatial (the time axis of a 4-D file, the component or gradient axis of an NRRD)."""
    ndim, spacing = len(meta["shape_on_disk"]), meta.get("spacing") or ()
    spatial = meta.get("affine_axes") or [i for i, s in enumerate(spacing) if s is not None]
    letters = dict(zip(spatial or range(ndim), "xyz", strict=False))
    return "".join(letters.get(i, "?") for i in reversed(range(ndim)))


def _simpleitk_layout(
    fmt: str, path: Path, selector: Selector, out: Tensor | None, fn: Callable[..., Any],
    into: Callable[..., Any],
) -> RawRecord:
    """A MetaImage or NRRD volume in the layout SimpleITK's ``GetArrayFromImage`` returns.

    The Rust reader returns the file's axis order (x first) in Fortran layout. Its transpose is the
    same bytes in ``(z, y, x)`` C order, a view with no copy. The selector indexes that z-first
    array; geometry, ``shape_on_disk`` and ``axis_order`` stay the whole file's. A C-ordered
    ``out`` of the selection's shape is filled through its transpose.
    """
    buf = None if out is None else out.numpy().T
    array, meta = _decode(path, buf, fn, into, _file_order(_index(selector)))
    meta = {
        **meta,
        "shape_on_disk": tuple(reversed(meta["shape_on_disk"])),
        "axis_order": _axis_order(meta),
        "scaling_applied": False,
    }
    if meta.get("affine_frame") == "RAS":
        meta.update(_ras_to_lps(meta))
    return _record(fmt, None if out is not None else np.asarray(array).T, meta, out)


def _ras_to_lps(meta: dict[str, Any]) -> dict[str, Any]:
    """The affine and origin of an RAS file in LPS, the frame SimpleITK converts every file to."""
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    origin = meta.get("origin")
    if origin is not None:
        origin = tuple(-v if i < 2 else v for i, v in enumerate(origin))
    return {"affine": flip @ np.asarray(meta["affine"]), "origin": origin, "affine_frame": "LPS"}
