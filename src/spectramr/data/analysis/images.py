"""NIfTI files as :class:`~spectramr.data.analysis.records.Image` of one declared layout."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.data.analysis.records import Image
from spectramr.data.readers import Selector, read
from spectramr.data.readers.headers import nifti_attrs

__all__ = ["SUFFIXES", "VALUES", "Header", "Layout"]

SUFFIXES = (".nii.gz", ".nii")
_SECONDS = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}


@dataclass(frozen=True)
class Values:
    """``complex`` is whether the file must hold complex numbers. ``load`` turns what it stores
    into the tensor the steps take, ``store`` back."""

    complex: bool
    selector: Selector
    load: Callable[[Tensor, Path], Tensor]
    store: Callable[[Tensor], Tensor]


def _whole(x: Tensor, path: Path) -> Tensor:
    if x.is_floating_point() and not bool((x == x.round()).all()):
        raise ValueError(f"{path}: labels must be whole numbers")
    return x.to(torch.int32)


def _mask(x: Tensor, path: Path) -> Tensor:
    if not bool(((x == 0) | (x == 1)).all()):
        raise ValueError(f"{path}: a mask holds 0 and 1 alone; declare kind labels for others")
    return x != 0


def _smallest_int(x: Tensor) -> Tensor:
    low, high = x.aminmax()
    return x.to(torch.int16 if low >= -32768 and high <= 32767 else torch.int32)


VALUES: dict[str, Values] = {
    "real": Values(
        False, Selector(float_dtype="float32"), lambda x, _: x,
        lambda x: x.to(torch.float32),
    ),
    "whole": Values(False, Selector(), _whole, _smallest_int),
    "mask": Values(False, Selector(), _mask, lambda x: x.to(torch.uint8)),
    "complex": Values(
        True, Selector(), lambda x, _: x.to(torch.complex64),
        lambda x: x.to(torch.complex64),
    ),
}  # fmt: skip


def _shape(stored: tuple[int, ...], axes: tuple[int, ...]) -> tuple[int, ...]:
    """``stored`` as spatial axes and at most one or two more: NIfTI keeps a vector on its fifth
    axis, and writers differ on trailing axes of one."""
    s = tuple(int(n) for n in stored)
    if len(s) == 2:
        s = (*s, 1)
    if len(s) == 5 and s[3] == 1 and 5 not in axes:
        s = (*s[:3], s[4])
    while len(s) > max(axes) and s[-1] == 1:
        s = s[:-1]
    return s


@dataclass(frozen=True)
class Header:
    """What the header of an image says; ``tr_s`` is None where it gives no time or no unit.
    ``header`` holds the reader's attributes."""

    shape: tuple[int, ...]
    affine: np.ndarray
    tr_s: float | None
    header: Mapping[str, Any]


@dataclass(frozen=True)
class Layout:
    """The images of one kind: their value type and the numbers of axes they may have."""

    kind: str
    values: Values
    axes: tuple[int, ...]

    def check(self, path: Path) -> Header:
        """The header alone; raises when the file is not of this kind."""
        attrs = nifti_attrs(path)
        stored, dtype = attrs["shape_on_disk"], np.dtype(attrs["disk_dtype"])
        shape = _shape(stored, self.axes)
        if len(shape) not in self.axes:
            raise ValueError(
                f"{path}: kind {self.kind!r} has {' or '.join(map(str, self.axes))} axes, "
                f"the file is {tuple(stored)}"
            )
        if (dtype.kind == "c") != self.values.complex:
            raise ValueError(f"{path}: kind {self.kind!r} cannot hold {dtype} values")
        tr, unit = attrs.get("tr"), attrs["xyzt_units"][1]
        tr_s = float(tr) * _SECONDS[unit] if tr and unit in _SECONDS else None
        return Header(shape, np.asarray(attrs["affine"], dtype=np.float64), tr_s, attrs)

    def read(self, spec: AnalysisInput, path: Path, device: Any) -> Image:
        header = self.check(path)
        record = read(path, self.values.selector)
        data = self.values.load(record.array.to(device).reshape(header.shape).contiguous(), path)
        return Image(data, header.affine, spec.tr_s or header.tr_s, header=dict(record.attrs))

    def to_host(self, image: Image) -> Image:
        """``image`` as its file stores it, in host memory; :meth:`write` takes either."""
        return image.like(self.values.store(image.data).cpu())

    def write(self, path: Path, image: Image) -> None:
        from spectramr.data.plane.writers.service import WRITER

        array = self.to_host(image).data.numpy()
        zooms = None
        if image.tr_s is not None and array.ndim == 4:
            zooms = (*image.voxel_mm, image.tr_s)
        path.parent.mkdir(parents=True, exist_ok=True)
        WRITER.write_volume(path, array, image.affine, zooms=zooms, units="mm")
