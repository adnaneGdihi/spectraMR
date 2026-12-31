"""The records the reader facade returns: ``RawRecord`` (array + ``ReadAttrs``) and
``ArrayHeader`` (one stored array's shape, dtype and NIfTI geometry, from the header alone)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np
from torch import Tensor

#: ``(x, y, z[, channels])`` of a volume as the loader serves it, and its affine to RAS mm.
Place = tuple[tuple[int, ...], np.ndarray]


class ReadAttrs(TypedDict, total=False):
    """The array-reader keys in ``RawRecord.attrs``; the library readers stay inside them.

    Native formats declare their own sets in ``native_attrs`` (ISMRMRD, TWIX and ``.pt`` add keys).
    """

    source_format: str
    shape_on_disk: tuple[int, ...]
    disk_dtype: np.dtype
    affine: np.ndarray | None
    spacing: tuple[float | None, ...] | None
    scl_slope: float
    scl_inter: float
    scaling_applied: bool
    key: str
    series_instance_uid: str
    h5_attrs: dict[str, Any]
    file_attrs: dict[str, Any]
    # NIfTI header fields, as nibabel's accessors return them.
    intent_code: int
    intent_name: str
    xyzt_units: tuple[Any, Any]
    dim_info: tuple[int | None, int | None, int | None]
    slice_code: int
    slice_duration: float
    slice_start: int
    slice_end: int
    tr: float | None
    qform_code: int
    sform_code: int
    extensions: list[tuple[int, int]]
    # MetaImage and NRRD: the SimpleITK layout, and the affine frame the native reader states.
    axis_order: str
    affine_frame: str | None
    affine_axes: tuple[int, ...] | None
    origin: tuple[float, ...] | None
    origin_declared: bool
    center_of_rotation: tuple[float, ...] | None
    anatomical_orientation: str | None
    compressed: bool
    encoding: str
    nrrd_version: int
    frame: str
    photometric: str
    acquisition: dict[str, Any]


READ_ATTR_KEYS: frozenset[str] = frozenset(ReadAttrs.__annotations__)


@dataclass(frozen=True)
class RawRecord:
    """The array as the library returned it, in on-disk axis order and dtype (k-space or image).

    ``attrs`` carries
    ``source_format``, ``affine`` (float64 or None), ``spacing``, ``disk_dtype``,
    ``scl_slope``/``scl_inter`` and ``scaling_applied``.
    """

    array: Tensor
    attrs: ReadAttrs = field(default_factory=lambda: ReadAttrs())


@dataclass(frozen=True)
class ArrayHeader:
    """Shape and on-disk dtype of one stored array, from the file header; ``key`` names it in a container.

    NIfTI also fills the geometry as nibabel returns it: ``affine`` (``img.affine``, float64),
    ``zooms`` (``header.get_zooms()``, the time entry included for 4-D) and the effective
    ``scl_slope``/``scl_inter`` (``img.dataobj.slope``/``inter``: 1 and 0 when unscaled, as
    ``RawRecord.attrs``); formats without them leave None.
    """

    key: str | None
    shape: tuple[int, ...]
    dtype: np.dtype
    affine: np.ndarray | None = field(default=None, compare=False)
    zooms: tuple[float, ...] | None = None
    scl_slope: float | None = None
    scl_inter: float | None = None


__all__ = ["READ_ATTR_KEYS", "ArrayHeader", "RawRecord", "ReadAttrs"]
