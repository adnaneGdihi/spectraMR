"""NUFFT Utilities

This module contains helper functions for Non-Uniform Fast Fourier Transform (NUFFT)
operations, specifically for handling trajectory-based reconstruction.
"""

import logging

import torch

from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch

logger = logging.getLogger(__name__)


def apply_nufft_adjoint(
    kspace: torch.Tensor,
    trajectory: torch.Tensor,
    dcf: torch.Tensor | None = None,
    im_size: tuple[int, int] = (256, 256),
    device: torch.device | None = None,
    backend: str = nufft_dispatch.DEFAULT,
) -> torch.Tensor:
    """Apply NUFFT Adjoint operation (K-Space -> Image).

    Handles dimension reshaping and density compensation, then the shared NUFFT dispatch.

    Args:
        kspace: Input k-space data (B, C, N) or (B, N)
        trajectory: K-space trajectory (B, N, 2) or (B, 2, N)
        dcf: Density Compensation Function (B, N) or (B, 1, N)
        im_size: Target image size (H, W)
        device: Device to perform operation on
        backend: a ``data.nufft_backend`` name

    Returns:
        Reconstructed image (B, C, H, W)
    """
    nufft_dispatch.check(backend)
    device = device or kspace.device

    # Ensure dimensions are correct for tkbn
    # Handle potential extra batch dimension from collation (B, 1, ...)
    if kspace.ndim == 4 and kspace.shape[1] == 1:
        kspace = kspace.squeeze(1)

    if trajectory.ndim == 4 and trajectory.shape[1] == 1:
        trajectory = trajectory.squeeze(1)

    if dcf is not None and dcf.ndim == 3 and dcf.shape[1] == 1:
        dcf = dcf.squeeze(1)

    # kspace: (B, C, N)
    # traj: (B, N, 2) -> (B, 2, N) [Transpose needed if loaded as (N, 2)]
    if trajectory.ndim == 3 and trajectory.shape[-1] == 2:
        ktraj = trajectory.transpose(1, 2)  # (B, 2, N)
    else:
        ktraj = trajectory

    # Apply Density Compensation Function if available
    # This pre-weights k-space for better conditioning
    kspace_input = kspace
    if dcf is not None:
        # Ensure broadcasting: kspace (B, C, N) * dcf (B, 1, N)
        if dcf.ndim == 2:
            dcf = dcf.unsqueeze(1)
        kspace_input = kspace * dcf

    # Move inputs to device
    if kspace_input.device != device:
        kspace_input = kspace_input.to(device)
    if ktraj.device != device:
        ktraj = ktraj.to(device)

    # (B, C, H, W)
    image = nufft_dispatch.adjoint(backend, kspace_input, ktraj, im_size)

    return image
