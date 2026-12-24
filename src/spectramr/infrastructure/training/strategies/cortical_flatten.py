"""Resampling a batch pair onto the canonical cortical disk."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def flatten_pair_to_disk(
    input_batch: torch.Tensor, target_batch: torch.Tensor, grid: Any, owner: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample the pair onto the canonical disk with ``batch['cortex_flatten_grid']``."""
    if not isinstance(grid, torch.Tensor):
        raise ValueError(
            f"{owner} reconstructs in flattened cortical coordinates and needs "
            "batch['cortex_flatten_grid']; declare data.expose.cortex_flatten_grid: true "
            "or use a raw-coordinate strategy."
        )
    grid = grid.to(input_batch.device)
    kw = {"mode": "bilinear", "padding_mode": "zeros", "align_corners": True}
    return F.grid_sample(input_batch, grid, **kw), F.grid_sample(target_batch, grid, **kw)


def disk_laplacian(x: torch.Tensor) -> torch.Tensor:
    """5-point Laplacian of each channel on the canonical disk grid."""
    # Filled on the device; ``new_tensor`` of a list is a blocking copy.
    kernel = x.new_zeros(3, 3)
    kernel[1] = kernel[:, 1] = 1
    kernel[1, 1] = -4
    kernel = kernel.view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    return F.conv2d(x, kernel, padding=1, groups=x.shape[1])
