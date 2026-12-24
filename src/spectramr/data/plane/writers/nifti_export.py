"""The write half of ``data/nifti_export.py`` on the plane ``WriterService``: the owner's suffix,
shape and finiteness checks and messages; the cast and the encode run natively. The geometry
parse and the read-back checks stay with the owner (README row 31).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from spectramr.data.plane.writers.service import WRITER, VolumeLayout

if TYPE_CHECKING:
    from spectramr.data.nifti_export import VoxelGeometry

__all__ = ["write_slice_first_nifti", "write_slice_last_nifti"]


def _float32(volume: Any, geometry: VoxelGeometry) -> np.ndarray:
    if tuple(volume.shape) != (geometry.n_slices, geometry.rows, geometry.cols):
        raise ValueError(
            f"volume {tuple(volume.shape)} does not match the geometry it is being "
            f"written with ({geometry.n_slices}, {geometry.rows}, {geometry.cols})"
        )
    return WRITER.cast(volume.detach().cpu().numpy(), "float32")


def write_slice_first_nifti(path: str | Path, volume: Any, geometry: VoxelGeometry) -> Path:
    """Write ``[S, H, W]`` float32 to ``path`` (which MUST end ``.nii.gz``, for SynthSeg's keys)."""
    out = Path(path)
    if out.name.endswith(".nii"):
        raise ValueError(
            f"{out.name}: SynthSeg's QC-csv subject key and its output filename only "
            "line up for '.nii.gz'. See this function's docstring."
        )
    if not out.name.endswith(".nii.gz"):
        raise ValueError(f"{out.name}: expected a '.nii.gz' path")
    if volume.ndim != 3:
        raise ValueError(f"expected [S, H, W], got {tuple(volume.shape)}")
    array = _float32(volume, geometry)
    if not np.isfinite(array).all():
        raise ValueError(
            "volume contains non-finite values; SynthSeg's percentile rescale would "
            "propagate them into every label"
        )
    WRITER.write_volume(out, array, geometry.affine(), zooms=geometry.zooms(), units="mm")
    return out


def write_slice_last_nifti(path: str | Path, volume: Any, geometry: VoxelGeometry) -> Path:
    """Write ``[S, H, W]`` float32 on disk as ``(H, W, S)``, the training loaders' layout."""
    out = Path(path)
    if not out.name.endswith((".nii.gz", ".nii")):
        raise ValueError(f"{out.name}: expected a '.nii.gz' or '.nii' path")
    array = _float32(volume, geometry)
    if not np.isfinite(array).all():
        raise ValueError("volume contains non-finite values")
    WRITER.write_volume(
        out,
        array,
        geometry.affine(),
        layout=VolumeLayout.SLICE_LAST,
        zooms=(geometry.row_mm, geometry.col_mm, geometry.slice_mm),
        units="mm",
    )
    return out
