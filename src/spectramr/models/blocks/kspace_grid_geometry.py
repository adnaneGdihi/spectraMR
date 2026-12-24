"""Encoder-grid geometry shared by the k-space attention blocks: mask alignment and conjugate subsampling.

Every encoder level is a centre crop of k-space with unchanged ``delta k`` and DC at ``N // 2``,
so a mask is sliced, never interpolated, and a column distance means the same physical
``delta k`` at every level. The subsample serves
:class:`~spectramr.models.blocks.dual_domain_attention_kan.RadialBandAttention`.
"""

from __future__ import annotations

import torch


def _crop_offset(full: int, size: int) -> int:
    """Start of the ``size`` window that the encoder's ``KSpaceCrop`` chain leaves.

    Every ``KSpaceCrop`` keeps DC on ``n // 2``, so a chain of them and a one-step
    crop agree: the window starts where DC lands on ``size // 2``.
    """
    return full // 2 - size // 2


def align_mask_to_grid(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Centre-crop an acquisition mask onto a ``[B, 1, height, width]`` feature grid.

    The encoder downsamples with ``KSpaceCrop``, so the level grid IS the centre
    crop of the full grid and the mask is sliced with the same arithmetic --
    never interpolated, and never through ``KSpaceCrop`` itself, whose
    ``/ scale_factor`` would turn a binary mask into halves. Channels reduce by
    ``amin``: a bin is observed only where every channel observed it.
    """
    if mask.dim() != 4:
        raise ValueError(f"mask must be [B, C, H, W]; got shape {tuple(mask.shape)}")
    if height > mask.shape[-2] or width > mask.shape[-1]:
        raise ValueError(
            f"feature grid ({height}, {width}) is larger than the mask "
            f"({mask.shape[-2]}, {mask.shape[-1]}); the mask must be the full-resolution one"
        )
    cropped = crop_to_level_grid(mask, height, width)
    return (cropped.amin(dim=1, keepdim=True) > 0).to(mask.dtype)


def crop_to_level_grid(plane: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Slice a full-resolution ``[..., H, W]`` plane onto an encoder level's grid.

    The window is the one the ``KSpaceCrop`` chain leaves, and values are not
    rescaled: a mask or a coordinate keeps its full-grid meaning at every level.
    """
    full_h, full_w = plane.shape[-2], plane.shape[-1]
    if height > full_h or width > full_w:
        raise ValueError(
            f"feature grid ({height}, {width}) is larger than the plane "
            f"({full_h}, {full_w}); the plane must be the full-resolution one"
        )
    start_h, start_w = _crop_offset(full_h, height), _crop_offset(full_w, width)
    return plane[..., start_h : start_h + height, start_w : start_w + width]


def conjugate_partner(flat_idx: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Flat index of the ``k -> -k`` partner about DC at ``(H // 2, W // 2)``."""
    row, col = flat_idx // width, flat_idx % width
    return ((2 * (height // 2) - row) % height) * width + (2 * (width // 2) - col) % width
