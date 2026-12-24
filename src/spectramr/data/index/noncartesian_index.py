"""The ``noncartesian_samples`` index: k-space off the grid, one folder of arrays per slice.

A manifest v1 record names the slice's samples (``path``, complex ``(C, M)``), its reference image
(``target_path``, ``(H, W)``) and its coil maps (``coil_map_path``, complex ``(C, H, W)``). The
geometry lies beside the samples under two fixed names, the first of which states its unit:

* ``trajectory_rad_per_voxel.npy``, ``(2, M)`` in ``[-pi, pi]``, row 0 along the image's first axis;
* ``density.npy``, the ``(M,)`` density weights, not negative.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from spectramr.data.index.manifest_v1 import read_v1
from spectramr.data.readers import read

__all__ = ["DENSITY", "ROUTE", "TRAJECTORY", "build_noncartesian_index", "read_geometry"]

#: The ``data.dataset_type`` this index serves.
ROUTE = "noncartesian_samples"
TRAJECTORY = "trajectory_rad_per_voxel"
DENSITY = "density"
#: No trajectory of an image in radians per voxel stays this close to zero; one in cycles does.
_CYCLES_PER_VOXEL = 0.5


def build_noncartesian_index(index_path: str | Path | None) -> list[dict[str, Any]]:
    """The records of the manifest at ``data.source.index_path``, each with all of its files."""
    knob = "data.source.index_path"
    if not index_path:
        raise ValueError(f"dataset_type 'noncartesian_samples' reads a manifest: set {knob}.")
    records = read_v1(index_path, knob=knob).records
    if not records:
        raise ValueError(f"{knob}={str(index_path)!r} lists no records; nothing to load.")
    for record in records:
        for key in ("target_path", "sensitivity_path"):
            if key not in record:
                raise ValueError(f"{knob}: record {record['manifest_id']!r} has no {key!r}.")
        folder = Path(record["primary_path"]).parent
        record["trajectory_path"] = str(folder / f"{TRAJECTORY}.npy")
        record["density_path"] = str(folder / f"{DENSITY}.npy")
    return records


def read_geometry(record: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(trajectory, density)`` of ``record``, float32; raises on a wrong shape, unit or value."""
    path = record["trajectory_path"]
    trajectory = torch.as_tensor(read(path).array).to(torch.float32)
    if trajectory.ndim != 2 or trajectory.shape[0] != 2:
        raise ValueError(f"{path}: a trajectory is (2, M), got {tuple(trajectory.shape)}.")
    extent = float(trajectory.abs().max())
    # NaN fails both comparisons.
    if not _CYCLES_PER_VOXEL < extent <= math.pi * (1 + 1e-6):
        raise ValueError(
            f"{path}: the largest |k| is {extent:.4g}; radians per voxel lie in [-pi, pi], and "
            f"an extent of {_CYCLES_PER_VOXEL} or less means cycles per voxel."
        )
    path = record["density_path"]
    density = torch.as_tensor(read(path).array).to(torch.float32)
    if tuple(density.shape) != tuple(trajectory.shape[1:]):
        raise ValueError(
            f"{path}: {tuple(density.shape)} weights for {trajectory.shape[1]} samples."
        )
    if not (bool((density >= 0).all()) and bool(density.sum().isfinite()) and bool(density.any())):
        raise ValueError(f"{path}: density weights must be finite, not negative and not all zero.")
    return trajectory, density
