"""Patch-grid diagnostics for k-space patch tokens: the Q8 falsifier and the ghost ratio.

A shared un-patchify head applies one systematic response to every ``p x p`` k-space tile. The
error then repeats with period ``p`` in k-space (it peaks at multiples of ``1/p``), which in the
image is a set of copies of the object shifted by multiples of ``N/p`` pixels.

``intra_patch_modulation`` measures the first signature from the error alone. ``ghost_ratio``
measures the second; a shifted copy is defined relative to the object, so it also takes the
reference k-space. The tile grid starts at index 0, as the patch stems tile it.
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c

__all__ = [
    "fold_patches",
    "ghost_ratio",
    "image_error_kspace",
    "intra_patch_modulation",
    "white_modulation_floor",
]

_TINY = 1e-30


def fold_patches(x: torch.Tensor, patch: int) -> torch.Tensor:
    """``[..., H, W]`` -> ``[..., H/p, W/p, p, p]``: every tile, offsets on the last two axes.

    Raises:
        ValueError: ``patch`` is below 2, or does not divide ``H`` and ``W``.
    """
    if patch < 2:
        raise ValueError(f"patch must be >= 2, got {patch}.")
    h, w = x.shape[-2], x.shape[-1]
    if h % patch or w % patch:
        raise ValueError(f"patch {patch} does not tile a {h}x{w} grid; refusing to crop.")
    tiles = x.reshape(*x.shape[:-2], h // patch, patch, w // patch, patch)
    return tiles.transpose(-3, -2)


def white_modulation_floor(shape: tuple[int, ...], patch: int) -> float:
    """``1/sqrt(n_tiles)``: the modulation that white k-space error reaches by chance."""
    return float((shape[-2] // patch) * (shape[-1] // patch)) ** -0.5


def intra_patch_modulation(err_k: torch.Tensor, patch: int) -> torch.Tensor:
    """std/mean of the ``p x p`` folded ``|e|^2``; one value per leading index.

    Each tile is divided by its own mean before folding, so the radial envelope of the error
    (dominated by the few tiles near DC) cannot pose as a periodic pattern. White error gives
    about :func:`white_modulation_floor`; a tile-periodic error gives values well above it.

    Args:
        err_k: Complex or real k-space error ``[..., H, W]``.
        patch: Tile side ``p``.
    """
    tiles = fold_patches(err_k.abs().square().float(), patch)
    tiles = tiles / tiles.mean(dim=(-2, -1), keepdim=True).clamp_min(_TINY)
    folded = tiles.mean(dim=(-4, -3))
    return folded.std(dim=(-2, -1), unbiased=False) / folded.mean(dim=(-2, -1)).clamp_min(_TINY)


def ghost_ratio(err_k: torch.Tensor, ref_k: torch.Tensor, patch: int) -> torch.Tensor:
    """Energy of the error's copies of the object at nonzero ``N/p`` shifts, over the object's.

    Fitting ``err = ref * g`` with ``g`` p-periodic gives one complex gain per tile offset;
    multiplying k-space by offset harmonic ``(a, b)`` shifts the image by ``(aH/p, bW/p)``,
    so the fitted gain minus its unweighted offset mean (harmonic ``(0, 0)``) is exactly the
    sum of the shifted copies. Their energy is computed in k-space (Parseval). Subtracting the
    ``|ref|^2``-weighted mean instead would give the residual after the best global rescale,
    which under-reads the copies when DC sits on a tile corner.

    Args:
        err_k: Complex k-space error ``[..., H, W]``.
        ref_k: Complex reference k-space, same shape.
        patch: Tile side ``p``.
    """
    if err_k.shape != ref_k.shape:
        raise ValueError(f"err_k {tuple(err_k.shape)} and ref_k {tuple(ref_k.shape)} differ.")
    ref_power = fold_patches(ref_k.abs().square().float(), patch).sum(dim=(-4, -3))
    cross = fold_patches(ref_k.conj() * err_k, patch).sum(dim=(-4, -3))
    total = ref_power.sum(dim=(-2, -1), keepdim=True).clamp_min(_TINY)
    gain = cross / ref_power.clamp_min(_TINY)
    zero_shift = gain.mean(dim=(-2, -1), keepdim=True)
    ghost = (ref_power * (gain - zero_shift).abs().square()).sum(dim=(-2, -1))
    return ghost / total[..., 0, 0]


def image_error_kspace(pred: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fft2c(pred - ref), fft2c(ref))`` for image-domain volumes ``[..., H, W]``."""
    # Cast here: fft2c reads a real [B, 2, H, W] as interleaved real/imag.
    pred, ref = (t if t.is_complex() else t.float().to(torch.complex64) for t in (pred, ref))
    return fft2c(pred - ref), fft2c(ref)
