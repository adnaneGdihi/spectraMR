"""Files for a predicted volume: the NIfTI, and the representation behind it."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from spectramr.data.plane.writers.service import WriterService

logger = logging.getLogger(__name__)

_PLY_FIELDS = ("x", "y", "z", "sigma_x", "sigma_y", "sigma_z", "amplitude")


def write_volume_outputs(
    out_dir: Path, name: str, volume: np.ndarray, primitives: dict[str, np.ndarray]
) -> None:
    """``name.nii.gz`` for ``volume`` (voxel grid, identity affine), plus per ``primitives``:

    ``gaussians`` ``[N, 7]`` (centre, sigma, amplitude; voxels) as ``.ply``;
    ``occupancy`` on the voxel grid as the ``.obj`` of its 0.5 level set.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    WriterService().write_volume(out_dir / f"{name}.nii.gz", volume.astype(np.float32))
    gaussians = primitives.get("gaussians")
    if gaussians is not None:
        header = "\n".join(
            [f"element vertex {len(gaussians)}", *[f"property float {f}" for f in _PLY_FIELDS]]
        )
        np.savetxt(
            out_dir / f"{name}.ply",
            gaussians,
            fmt="%.5g",
            header=f"ply\nformat ascii 1.0\n{header}\nend_header",
            comments="",
        )
    occupancy = primitives.get("occupancy")
    if occupancy is not None:
        if not occupancy.min() < 0.5 < occupancy.max():
            logger.warning("%s: occupancy never crosses 0.5, so there is no surface to mesh.", name)
            return
        # Every training start imports this module, and only a mesh needs scikit-image.
        from skimage.measure import marching_cubes

        vertices, faces, _, _ = marching_cubes(occupancy, level=0.5)
        with open(out_dir / f"{name}.obj", "w", encoding="utf-8") as handle:
            np.savetxt(handle, vertices, fmt="v %.3f %.3f %.3f")
            np.savetxt(handle, faces + 1, fmt="f %d %d %d")
