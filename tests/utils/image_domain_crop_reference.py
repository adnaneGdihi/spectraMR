"""Torch reference for the plane's ``image_domain_crop_or_pad``: centre crop or zero-pad in image
space, then restore the never-acquired lines to exact zeros."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def _centre_crop_or_pad(image: torch.Tensor, axis: int, target: int) -> torch.Tensor:
    """Centre-crop or zero-pad one axis of ``image`` to ``target`` samples.

    The centre is index ``n // 2`` (the DC position ``fft2c`` assumes), so the sample
    there stays at ``target // 2``. ``(n - t) // 2`` is the same offset only when the
    two extents share parity.
    """
    current = image.shape[axis]
    if current > target:
        start = current // 2 - target // 2
        return image.narrow(axis, start, target)
    if current < target:
        before = target // 2 - current // 2
        shape = list(image.shape)
        shape[axis] = target
        padded = image.new_zeros(shape)
        padded.narrow(axis, before, current).copy_(image)
        return padded
    return image


def _line_support(kspace: torch.Tensor, axis: int) -> torch.Tensor:
    """1-D bool over ``axis``: the lines that carry energy anywhere in the volume."""
    dims = tuple(d for d in range(kspace.ndim) if d != axis % kspace.ndim)
    return kspace.abs().sum(dim=dims) > 0


def _remap_support(support: torch.Tensor, n_out: int) -> torch.Tensor:
    """``support`` of an ``n_in``-line axis on the ``n_out``-line grid of the resized image.

    Resizing the image by ``n_out / n_in`` keeps the k-space extent and scales the line
    spacing by ``n_in / n_out``, so output line ``j`` sits at input position
    ``(j - n_out // 2) * n_in / n_out + n_in // 2``; it is acquired when the nearest
    input line is. The identity when ``n_out == n_in``.
    """
    n_in = support.numel()
    if n_in == n_out:
        return support
    j = torch.arange(n_out, dtype=torch.float64, device=support.device)
    index = torch.round((j - n_out // 2) * n_in / n_out + n_in // 2).long()
    inside = (index >= 0) & (index < n_in)
    out = torch.zeros(n_out, dtype=torch.bool, device=support.device)
    out[inside] = support[index[inside]]
    return out


def crop_or_pad_kspace_in_image_domain(kspace: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Complex ``(C, H, W, D)`` k-space resized to ``(C, *size, D)`` through its image."""
    height, width = size
    if kspace.shape[1] == height and kspace.shape[2] == width:
        return kspace
    rows = _remap_support(_line_support(kspace, 1), height)
    columns = _remap_support(_line_support(kspace, 2), width)
    image = ifft2c(kspace.permute(0, 3, 1, 2))
    image = _centre_crop_or_pad(image, -2, height)
    image = _centre_crop_or_pad(image, -1, width)
    out = fft2c(image).permute(0, 2, 3, 1)
    acquired = rows[None, :, None, None] & columns[None, None, :, None]
    return torch.where(acquired, out, torch.zeros_like(out)).contiguous()
