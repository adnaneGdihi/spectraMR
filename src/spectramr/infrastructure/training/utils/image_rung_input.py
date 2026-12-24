"""Per-rung aliased input for image-domain arms that train on ``data.image_undersampling``.

The loader aliases ``input`` once, at the arm's ``base_acceleration``. A validation ladder that
feeds that same tensor to every rung scores one input R times; this rebuilds each rung's input
from the target with the loader's own transform: fft2c, Cartesian-lines mask, ifft2c, magnitude.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.sampling import MaskGenerator, MaskType


@lru_cache(maxsize=64)
def _rung_mask(
    height: int, width: int, acceleration: float, center_fraction: float
) -> torch.Tensor:
    return MaskGenerator().generate_mask(
        MaskType.CARTESIAN_LINES,
        (height, width),
        acceleration_factor=acceleration,
        center_fraction=center_fraction,
    )


def rung_plane_mask(
    height: int, width: int, acceleration: float, center_fraction: float, device: torch.device
) -> torch.Tensor:
    """The rung's Cartesian-lines mask, ``[1, 1, H, W]``, as the loader's re-alias builds it."""
    mask = _rung_mask(height, width, float(acceleration), float(center_fraction))
    return mask.to(device=device).view(1, 1, height, width)


def rung_measurement_from_target(
    target: torch.Tensor, acceleration: float, center_fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mask_R * fft2c(target), mask_R)``: the rung's k-space measurement of a ``[B, C, H, W]`` image."""
    if target.dim() != 4:
        raise ValueError(
            f"a validation rung's measurement needs a [B, C, H, W] target, got {tuple(target.shape)}."
        )
    mask = rung_plane_mask(*target.shape[-2:], acceleration, center_fraction, target.device)
    return fft2c(target) * mask, mask.expand(target.shape[0], -1, -1, -1)


def realias_from_target(
    target: torch.Tensor, acceleration: float, center_fraction: float
) -> torch.Tensor:
    """``|ifft2c(mask_R * fft2c(target))|`` for a ``[B, C, H, W]`` image target."""
    if target.dim() != 4:
        raise ValueError(
            f"re-aliasing a validation rung needs a [B, C, H, W] target, got {tuple(target.shape)}."
        )
    height, width = target.shape[-2:]
    mask = _rung_mask(height, width, float(acceleration), float(center_fraction))
    mask = mask.to(device=target.device).view(1, 1, height, width)
    return (
        ifft2c(fft2c(target) * mask)
        .abs()
        .to(target.dtype if not target.is_complex() else torch.float32)
    )
