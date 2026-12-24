"""A small slice of the ``noncartesian_samples`` route on disk: exact samples of a known image."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from spectramr.data.index.manifest_v1 import write_v1
from spectramr.infrastructure.physics.nufft import dispatch as nufft

SIZE, COILS = 32, 4


def radial(spokes: int = 48, samples: int = 64) -> torch.Tensor:
    angle = torch.arange(spokes) * math.pi / spokes
    radius = (torch.arange(samples) - samples // 2) * 2 * math.pi / samples
    return (torch.stack([angle.sin(), angle.cos()])[:, :, None] * radius).reshape(2, -1).float()


def slice_arrays(seed: int = 0) -> dict[str, torch.Tensor]:
    """An off-centre, asymmetric object: a flip or a swap of its axes changes it."""
    row, col = torch.meshgrid(*[torch.arange(SIZE).float()] * 2, indexing="ij")
    image = ((row - 12) ** 2 / 60 + (col - 18) ** 2 / 25 < 1).float()
    image[8:12, 16:19] += 1.0 + seed
    centres = [(0, 0), (0, SIZE), (SIZE, 0), (SIZE, SIZE)]
    maps = torch.stack(
        [torch.exp(-((row - r) ** 2 + (col - c) ** 2) / (2 * SIZE**2)) for r, c in centres]
    )
    maps = (maps / maps.square().sum(0).sqrt()).to(torch.complex64)
    trajectory = radial()
    return {
        "samples": nufft.forward("native", (maps * image)[None], trajectory)[0],
        "trajectory_rad_per_voxel": trajectory,
        "density": nufft.dcf("native", trajectory, (SIZE, SIZE)),
        "coil_maps": maps,
        "reference": image,
    }


def write_slices(root: Path, count: int = 2) -> Path:
    """``count`` slices, one per subject, under ``root``; returns the manifest."""
    rows = []
    for i in range(count):
        folder = root / f"s{i}"
        folder.mkdir(parents=True)
        for stem, value in slice_arrays(i).items():
            name = f"s{i}_samples" if stem == "samples" else stem
            np.save(folder / f"{name}.npy", value.numpy())
        rows.append(
            {
                "path": f"s{i}/s{i}_samples.npy",
                "target_path": f"s{i}/reference.npy",
                "coil_map_path": f"s{i}/coil_maps.npy",
                "subject_id": f"subject{i}",
                "contrast": "a",
                "target_contrast": "a",
                "pairing_status": "paired",
            }
        )
    return write_v1("manifest_from_pairs", root, "npy_slices", rows, root / "manifest.json")
