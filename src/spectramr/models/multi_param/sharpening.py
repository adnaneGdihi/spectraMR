"""A sharper image, and what of it was measured.

The measured extent of k-space is the rectangle between the outermost sampled lines. Filling the
lines skipped inside it is reconstruction; anything beyond it is added by a prior and never
measured. ``measured_only`` returns the image with nothing beyond the extent. ``learned_prior``
adds a network's detail there, and returns that part by itself too.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["SHARPENING_MODES", "SharpeningHead", "measured_extent"]

SHARPENING_MODES = ("measured_only", "learned_prior")


def measured_extent(mask: torch.Tensor) -> torch.Tensor:
    """``[..., H, W]`` 1 between the first and last sampled row and column of ``mask``, all 0 for
    an empty mask."""

    def between(hit: torch.Tensor) -> torch.Tensor:
        count = hit.cumsum(-1)
        return ((count > 0) & (count - hit.to(count.dtype) < count[..., -1:])).to(mask.dtype)

    return between(mask.amax(-1) > 0)[..., :, None] * between(mask.amax(-2) > 0)[..., None, :]


class SharpeningHead(nn.Module):
    """``sharp`` and ``sharp_log_var``, and for ``learned_prior`` ``added_detail``; the detail
    starts at 0."""

    def __init__(self, mode: str, width: int = 16) -> None:
        super().__init__()
        if mode not in SHARPENING_MODES:
            raise ValueError(f"sharpening must be one of {SHARPENING_MODES}, got {mode!r}")
        self.mode = mode
        self.body = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
        )
        self.out = nn.Conv2d(width, 2 if mode == "learned_prior" else 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(cast(torch.Tensor, self.out.bias))

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """``image`` ``[B, N_c, H, W]`` complex, the reconstruction; ``mask`` its sampled lines."""
        inside = measured_extent(mask)
        measured = ifft2c(fft2c(image) * inside).abs()
        out = self.out(self.body(measured.flatten(0, 1)[:, None])).unflatten(0, image.shape[:2])
        result = {"sharp": measured, "sharp_log_var": out[:, :, 0]}
        if self.mode == "learned_prior":
            detail = ifft2c(fft2c(out[:, :, 1].to(image.dtype)) * (1.0 - inside)).real
            result.update(sharp=measured + detail, added_detail=detail)
        return result
