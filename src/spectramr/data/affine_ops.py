"""nibabel's ``apply_affine``, ``aff2axcodes`` and ``as_closest_canonical`` from spectramr_io.

``core/orientation`` in the extension owns the orientation maths; this is the one Python handle on it.
The volume moves through the ``reorient`` tensor op (CPU here; a CUDA tensor runs the CUDA gather).
"""

from __future__ import annotations

import numpy as np
import torch

from spectramr.core.native_extension import extension_for, extension_submodule

_header = extension_submodule("affine and orientation helpers", "header")
_reorient = extension_submodule("volume reorientation", "reorient", ("canonical_tensor",))
extension_for("volume reorientation", ("reorient_plan", "reorient_cpu", "reorient_backends"))

apply_affine = _header.apply_affine
axcodes = _header.axcodes


def canonical(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``as_closest_canonical`` of a 3-D ``(X, Y, Z)`` array: a RAS+ copy and its affine, bitwise."""
    if data.ndim != 3:
        raise ValueError(f"canonical wants a 3-D (X, Y, Z) volume, got shape {data.shape}")
    out, new_affine, _ = _reorient.canonical_tensor(torch.from_numpy(np.ascontiguousarray(data)), affine)
    return out.numpy(), new_affine


def canonical_zooms(
    zooms: tuple[float, ...], affine: np.ndarray, new_affine: np.ndarray
) -> tuple[float, ...]:
    """``zooms`` of the first three axes, permuted as ``canonical`` permuted the volume."""
    overlap = np.abs(new_affine[:3, :3].T @ affine[:3, :3])
    return tuple(zooms[int(j)] for j in overlap.argmax(axis=1))
