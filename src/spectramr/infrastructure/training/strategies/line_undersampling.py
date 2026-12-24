"""One owner for undersampling an image with a mask over its k-space lines (dim -1)."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def undersample_lines(image: torch.Tensor, mask_line: torch.Tensor) -> torch.Tensor:
    """Undersample ``image`` with a per-line mask in k-space; the result keeps its layout.

    ``image`` is an image, never k-space, in ``[B, C, H, W]`` layout (C may be
    interleaved real/imag). It round-trips through the centered orthonormal
    FFT (never raw ``torch.fft`` on complex k-space) and keeps the input
    layout/channel-count so the result drops straight into the recon
    backbone. The per-line mask (shape ``(W,)`` or ``(n_coils, W)``)
    broadcasts over the phase-encode columns of k-space.

    A single real channel (a magnitude image) returns the zero-filled magnitude:
    keeping ``.real`` would symmetrise the mask, since a real image's spectrum is
    Hermitian, and leak every mirrored, unacquired column into the input.
    """
    complex_in = torch.is_complex(image)
    even_channels = image.ndim == 4 and not complex_in and image.shape[1] % 2 == 0

    kspace = fft2c(image)  # complex (..., H, W); shares grad with mask
    # Broadcast the per-line mask over the column (phase-encode) axis; a mask already
    # shaped like k-space (SCAS's per-sample (B, 1, 1, W)) broadcasts as given.
    if mask_line.ndim == kspace.ndim:
        mask = mask_line
    else:
        mask = mask_line.reshape(*([1] * (kspace.ndim - 1)), -1)
    masked = ifft2c(kspace * mask)  # complex (..., H, W)

    if complex_in:
        return masked.reshape(image.shape).to(image.dtype)
    if even_channels:
        # Re-interleave real/imag to restore the [B, C, H, W] channel count.
        # fft2c collapsed C -> C//2 complex; view_as_real splits each back
        # into (real, imag) at a new trailing axis, then we fold it into C.
        b, c_half, h, w = masked.shape
        ri = torch.view_as_real(masked)  # (B, C//2, H, W, 2)
        recon = ri.permute(0, 1, 4, 2, 3).reshape(b, c_half * 2, h, w)
        return recon.to(image.dtype).reshape(image.shape)
    if image.ndim == 4 and image.shape[1] == 1:
        return masked.abs().to(image.dtype).reshape(image.shape)
    # Pure-real input (zero-phase): magnitude/real channel round-trips 1:1.
    return masked.real.to(image.dtype).reshape(image.shape)
