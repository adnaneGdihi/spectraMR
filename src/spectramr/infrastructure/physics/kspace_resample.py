"""Coarser voxels the way a scanner makes them: a smaller k-space, a window, a zero-filled grid.

Area averaging gives a coarse voxel the transfer of a box, a sinc that keeps falling up to the
edge and passes signal beyond it. A scan samples a finite extent and the reconstruction windows
it: the transfer is nearly flat, then drops. The window is spectramr_io's ``recon_apodization``.
"""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.resolution_adjoint import kspace_downsample, zero_pad

__all__ = ["resample_inplane_kspace"]


def _centre_ramp(n: int, m: int, device: torch.device) -> torch.Tensor:
    """Phase that moves an ``m``-sample grid onto the voxel centres of the same field of view.

    A cropped k-space keeps sample ``n // 2`` in place; voxel centres of a coarser grid sit
    elsewhere by a fraction of a voxel.
    """
    shift = (m // 2 + 0.5) / m - (n // 2 + 0.5) / n
    f = torch.arange(m, device=device, dtype=torch.float32) - m // 2
    return torch.polar(torch.ones_like(f), 2.0 * math.pi * shift * f)


def resample_inplane_kspace(
    volume: torch.Tensor,
    size: tuple[int, int],
    *,
    apodization: float,
    return_to_source_grid: bool,
) -> torch.Tensor:
    """Magnitude of ``[S, H, W]`` after keeping the central ``size`` block of its k-space.

    ``apodization`` in ``[0, 1]`` is the strength of the Hamming window over the kept block
    (0: a hard cut, which rings). With ``return_to_source_grid`` the block is zero-filled back to
    ``H x W``, otherwise the result is on the ``size`` grid of the same field of view.
    """
    if not 0.0 <= apodization <= 1.0:
        raise ValueError(f"apodization must be in [0, 1]; got {apodization}")
    rows, cols = volume.shape[-2:]
    k = kspace_downsample(fft2c(volume.to(torch.complex64)), size)
    if apodization > 0.0:
        low = ifft2c(k).unsqueeze(1)
        low = apply_degradation("recon_apodization", low, apodization, window="hamming")
        k = fft2c(low.squeeze(1))
    if return_to_source_grid:
        return ifft2c(zero_pad(k, (rows, cols))).abs()
    ramp = _centre_ramp(rows, size[0], k.device)[:, None] * _centre_ramp(cols, size[1], k.device)
    # The orthonormal pair spreads the same energy over fewer samples.
    return ifft2c(k * ramp).abs() * math.sqrt(size[0] * size[1] / (rows * cols))
