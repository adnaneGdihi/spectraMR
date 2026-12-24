"""Rasterising continuous trajectories onto the Cartesian grid."""

import numpy as np
import torch


def trajectory_bin_indices(
    trajectory: torch.Tensor, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid ``(row, col)`` of every trajectory sample, in sample order.

    The one owner of the rasteriser's index rule, so the nested trajectory ladder
    (:mod:`~spectramr.infrastructure.physics.trajectory_ladder`) bins samples
    exactly as :meth:`_rasterize_trajectory` does. ``[-pi, pi]`` maps to
    ``[0, N]`` with ``k = 0`` on bin ``N // 2``; each sample goes to its nearest
    bin, then clamps to the grid. Flooring sent a sample on the centre line to
    either side by the sign of a float residue (``cos(pi/2) = -4.4e-8``), so a
    0/90-degree spoke pair was not a transpose pair (#2551).
    """
    x_norm = trajectory[0] / (2 * np.pi) + 0.5
    y_norm = trajectory[1] / (2 * np.pi) + 0.5
    x_idx = torch.round(x_norm * width).long().clamp(0, width - 1)
    y_idx = torch.round(y_norm * height).long().clamp(0, height - 1)
    return y_idx, x_idx


def _rasterize_trajectory(
    self,
    trajectory: torch.Tensor,
    shape: tuple[int, ...],
    dcf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rasterize continuous trajectory onto Cartesian grid.

    Maps [-pi, pi] coordinates to [0, N-1] indices.
    Uses nearest neighbor regridding for binary masks.

    Args:
        trajectory: (2, N) tensor of k-space coordinates in [-pi, pi]
        shape: (H, W) or (C, H, W)
        dcf: Optional density compensation function (unused for binary mask)

    Returns:
        Binary mask tensor
    """
    if len(shape) == 3:
        H, W = shape[1], shape[2]
        channels = shape[0]
    else:
        H, W = shape[0], shape[1]
        channels = 1

    mask = torch.zeros((channels, H, W), dtype=torch.bool)  # device? will be moved later
    y_idx, x_idx = self.trajectory_bin_indices(trajectory, H, W)

    # Set mask
    if channels == 1:
        mask[0, y_idx, x_idx] = True
    else:
        mask[:, y_idx, x_idx] = True

    if len(shape) == 2:
        return mask[0]
    return mask
