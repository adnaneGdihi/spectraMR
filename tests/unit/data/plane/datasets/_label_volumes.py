"""Small label volumes on disk, as a user would bring them. All shapes are made up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.encodings import write_nifti

NAMES = {0: "background", 3: "white_matter", 7: "csf", 9: "gas", 12: "fat"}


def ball(shape: tuple[int, int, int], centre: tuple, radius: float, voxel: tuple) -> np.ndarray:
    axes = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    return sum(((a - c) * v) ** 2 for a, c, v in zip(axes, centre, voxel, strict=True)) <= radius**2


def head(voxel: tuple = (4.0, 4.0, 5.0), shape: tuple = (48, 52, 40)) -> np.ndarray:
    """``(L, A, S)``: fat about white matter, fluid on the subject's left and air at the front."""
    middle = tuple(n / 2 for n in shape)
    out = np.zeros(shape, np.int16)
    out[ball(shape, middle, 80, voxel)] = 12
    out[ball(shape, middle, 70, voxel)] = 3
    left = (middle[0] + 30 / voxel[0], *middle[1:])
    out[ball(shape, left, 20, voxel)] = 7
    front = (middle[0], middle[1] + 45 / voxel[1], middle[2])
    out[ball(shape, front, 15, voxel)] = 9
    return out


def write_heads(
    folder: Path, names: tuple[str, ...] = ("a", "b", "c"), **grid: Any
) -> dict[str, Any]:
    """One volume per name in ``folder``, and the ``labelled`` block that reads them."""
    voxel = grid.get("voxel", (4.0, 4.0, 5.0))
    for name in names:
        labels = torch.from_numpy(head(**grid))[None]
        write_nifti(
            labels, np.diag([-voxel[0], voxel[1], voxel[2], 1.0]), folder / f"{name}.nii.gz"
        )
    return {
        "pattern": str(folder / "{subject}.nii.gz"), "names": NAMES, "slice_mm": voxel[2],
        "train": [names[0]], "probe": [names[1]], "heldout": [names[2]],
    }  # fmt: skip
