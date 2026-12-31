"""nibabel's ``apply_affine``, ``aff2axcodes`` and ``as_closest_canonical`` from spectramr_io.

``core/orientation`` in the extension owns the orientation maths; this is the one Python handle on it.
The volume moves through the ``reorient`` tensor op (CPU here; a CUDA tensor runs the CUDA gather).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from spectramr.core.native_extension import extension_for, extension_submodule

_header = extension_submodule("affine and orientation helpers", "header")
_reorient = extension_submodule("volume reorientation", "reorient", ("canonical_tensor",))
_native = extension_for("volume reorientation", ("reorient_plan", "reorient_cpu", "reorient_backends"))

apply_affine = _header.apply_affine
axcodes = _header.axcodes


def canonical(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``as_closest_canonical`` of a 3-D ``(X, Y, Z)`` array: a RAS+ copy and its affine, bitwise."""
    if data.ndim != 3:
        raise ValueError(f"canonical wants a 3-D (X, Y, Z) volume, got shape {data.shape}")
    out, new_affine, _ = _reorient.canonical_tensor(torch.from_numpy(np.ascontiguousarray(data)), affine)
    return out.numpy(), new_affine


def canonical_tensor(x: torch.Tensor, affine: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """``x`` ``(..., X, Y, Z)`` as a RAS+ copy on its own device, bitwise, and its affine."""
    out, new_affine, _ = _reorient.canonical_tensor(x, affine)
    return out, new_affine


def canonical_shape(
    shape: Sequence[int], affine: np.ndarray
) -> tuple[tuple[int, int, int], np.ndarray]:
    """The three spatial extents and the affine that :func:`canonical_tensor` gives, from a header."""
    size = tuple(int(n) for n in shape)
    order, _, new_affine = _native.reorient_plan(affine, size)
    return tuple(size[i] for i in order), new_affine


def from_canonical(array: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """A RAS+ ``(..., X, Y, Z)`` as a view in the axis order of the file with ``affine``: the inverse of
    :func:`canonical_tensor`. The extents may differ from the file's; its directions decide."""
    order, flips, _ = _native.reorient_plan(affine, (1, 1, 1))
    lead = array.ndim - 3
    back = [lead + order.index(axis) for axis in range(3)]
    turned = array.transpose(*range(lead), *back)
    return np.flip(turned, tuple(lead + i for i in range(3) if flips[i]))


def canonical_zooms(
    zooms: tuple[float, ...], affine: np.ndarray, new_affine: np.ndarray
) -> tuple[float, ...]:
    """``zooms`` of the first three axes, permuted as ``canonical`` permuted the volume."""
    overlap = np.abs(new_affine[:3, :3].T @ affine[:3, :3])
    return tuple(zooms[int(j)] for j in overlap.argmax(axis=1))


def flip(
    array: np.ndarray, affine: np.ndarray, axis: int, column: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``array`` reversed along ``axis`` (a view), and the affine that keeps each voxel in place.

    ``column`` is the affine column that steps along ``axis``; unset, the one of the same number.
    """
    step = affine[:3, axis if column is None else column]
    moved = affine.copy()
    moved[:3, 3] += step * (array.shape[axis] - 1)
    moved[:3, axis if column is None else column] = -step
    return np.flip(array, axis), moved
