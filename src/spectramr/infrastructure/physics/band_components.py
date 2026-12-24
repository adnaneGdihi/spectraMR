"""Band-limited decomposition of an image: the differentiable half of ``band_partition``."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.subpixel_registration import (
    centred_fft,
    centred_ifft,
    spatial_dims,
)

__all__ = ["band_partition"]


def band_partition(x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Split ``x`` into band-limited components.

    Args:
        x: ``[B, C, *spatial]``, real or complex.
        masks: ``[L, *spatial]`` from :func:`band_masks`.

    Returns:
        ``[B, C, L, *spatial]``. Real input returns the real part, and the
        components then sum back to ``x`` wherever the masks partition the
        whole grid. Differentiable in ``x``.
    """
    spatial_dims(x)  # rank guard: 2-D or 3-D spatial
    if masks.shape[1:] != x.shape[2:]:
        raise ValueError(
            f"masks {tuple(masks.shape)} do not match the spatial extent of x {tuple(x.shape)}"
        )
    was_real = not torch.is_complex(x)
    k = centred_fft(x).unsqueeze(2)  # [B, C, 1, *spatial]
    bands = centred_ifft((k * masks.to(k.dtype)).reshape(x.shape[0], -1, *x.shape[2:])).reshape(
        x.shape[0], x.shape[1], masks.shape[0], *x.shape[2:]
    )
    return bands.real if was_real else bands
