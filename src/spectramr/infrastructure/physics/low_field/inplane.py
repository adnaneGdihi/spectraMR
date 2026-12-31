"""What a protocol's scanner does to an image whose contrast is given: voxels, blur and noise.

``blur_and_noise`` is the last step of ``convert_to_low_field``; ``show_on_scanner`` runs it on
slices of any dataset, whose tissue contrast it leaves as it is. SIMULATED.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.kspace_resample import resample_inplane_kspace
from spectramr.infrastructure.physics.low_field.noise import (
    add_noise,
    gaussian_inplane,
    head_level,
)
from spectramr.infrastructure.physics.low_field.protocols import (
    LowFieldContrast,
    LowFieldNoise,
    LowFieldProtocol,
)

__all__ = ["blur_and_noise", "scanner_grid", "show_on_scanner"]


def blur_and_noise(
    image: torch.Tensor,
    noise: LowFieldNoise,
    *,
    blur_px: float,
    level: Callable[[torch.Tensor], torch.Tensor],
    noise_scale: float,
    white: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Magnitude of ``image`` ``[..., S, H, W]`` after the blur and the noise of one contrast.

    ``level`` gives the brain mean of the blurred magnitude, the unit of ``noise.variance``.
    """
    clean = gaussian_inplane(image, blur_px).abs()
    return add_noise(
        clean, level(clean), variance=noise.variance, law=noise.law,
        correlation=(noise.slice, noise.row, noise.column), scale=noise_scale, white=white,
    )  # fmt: skip


def scanner_grid(
    protocol: LowFieldProtocol, shape: Sequence[int], spacing_mm: Sequence[float]
) -> tuple[int, int]:
    """The matrix of ``protocol``'s voxels over the field of view of an ``(H, W)`` image; raises
    where the image is already coarser."""
    pairs = list(zip(shape, spacing_mm, protocol.spacing_mm[1:], strict=True))
    if any(mm > coarse for _, mm, coarse in pairs):
        raise ValueError(
            f"voxels of {tuple(spacing_mm)} mm are coarser than the {protocol.spacing_mm[1:]} mm "
            f"of {protocol.name}: it cannot be simulated from them"
        )
    rows, cols = (max(1, round(n * mm / coarse)) for n, mm, coarse in pairs)
    return rows, cols


def show_on_scanner(
    images: torch.Tensor,
    protocol: LowFieldProtocol,
    contrast: str | LowFieldContrast,
    spacing_mm: Sequence[float],
    white: torch.Tensor,
    *,
    apodization: float = 0.6,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """Magnitudes ``[B, S, H, W]`` with ``protocol``'s in-plane voxels, blur and noise, on their own
    grid (bilinear, as a viewer shows them). ``white`` is ``[B, S, *scanner_grid(...)]`` complex.
    ``contrast`` is one of ``protocol``'s, by name, or a fit of the caller's own.
    """
    fit = protocol.contrast(contrast) if isinstance(contrast, str) else contrast
    grid, shape = (white.shape[-2], white.shape[-1]), images.shape
    coarse = resample_inplane_kspace(
        images.flatten(0, 1), grid, apodization=apodization, return_to_source_grid=False
    ).reshape(*shape[:2], *grid)
    row_mm, col_mm = (n * mm / g for n, mm, g in zip(shape[2:], spacing_mm, grid, strict=True))
    out = blur_and_noise(
        coarse, fit.noise, blur_px=fit.blur_mm / row_mm, noise_scale=noise_scale,
        level=lambda clean: head_level(clean, (row_mm, col_mm)).clamp_min(1e-12), white=lambda: white,
    )  # fmt: skip
    return F.interpolate(out, size=tuple(shape[2:]), mode="bilinear", align_corners=False)
