"""The retired Python NEX reduction, kept as the oracle spectramr_io.nex is compared against."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import centred_freqs


def phase_align(rep: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """``rep`` rotated by the global phase, per ``(slice, coil)`` plane, that best aligns it to ``ref``."""
    dot = (rep * ref.conj()).sum(dim=(-2, -1), keepdim=True)
    return rep * torch.exp(-1j * torch.angle(dot))


def phase_aligned_mean(reps: list[torch.Tensor], anchor: torch.Tensor) -> torch.Tensor:
    """Mean of ``reps`` after rotating each onto ``anchor``'s global phase."""
    return torch.stack([phase_align(r, anchor) for r in reps], dim=0).mean(dim=0)


def shift_kspace(kspace: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """Centred k-space of the image translated by ``(dy, dx)`` pixels (the Fourier shift theorem)."""
    if dy == 0.0 and dx == 0.0:
        return kspace
    h, w = kspace.shape[-2:]
    ky = centred_freqs(h, dtype=torch.float64)[:, None]
    kx = centred_freqs(w, dtype=torch.float64)[None, :]
    ramp = torch.exp(-2j * torch.pi * (ky * dy + kx * dx)).to(kspace.dtype)
    return kspace * ramp.to(kspace.device)
