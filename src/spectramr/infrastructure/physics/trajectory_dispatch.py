"""Trajectory dispatch by name (density compensation is nufft_ops.nufft2_dcf).

Split out of :mod:`spectramr.infrastructure.physics.trajectories`, which keeps the
vocabulary and :class:`TrajectoryFactory`.
"""

from typing import Literal

import torch

from spectramr.infrastructure.physics.trajectories import TrajectoryFactory


def get_trajectory(
    trajectory_type: Literal["radial", "golden_angle", "spiral", "epi"] = "radial",
    im_size: tuple[int, int] = (320, 320),
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience function to get trajectory by name.

    Args:
        trajectory_type: Type of trajectory
        im_size: Image dimensions
        **kwargs: Additional arguments for specific trajectory

    Returns:
        Tuple of (trajectory, dcf)
    """
    if trajectory_type == "radial":
        return TrajectoryFactory.get_radial_trajectory(im_size, **kwargs)
    elif trajectory_type == "golden_angle":
        return TrajectoryFactory.get_radial_trajectory(im_size, golden_angle=True, **kwargs)
    elif trajectory_type == "spiral":
        return TrajectoryFactory.get_spiral_trajectory(im_size, **kwargs)
    elif trajectory_type == "epi":
        return TrajectoryFactory.get_epi_trajectory(im_size, **kwargs)
    else:
        # ``cartesian`` lands here deliberately: it is a legal `data.trajectory` but not
        # a NUFFT family, so asking for it here is a caller bug, not a missing branch.
        raise ValueError(f"Unknown trajectory type: {trajectory_type}")
