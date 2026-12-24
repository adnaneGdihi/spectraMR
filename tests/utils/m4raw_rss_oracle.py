"""The retired Python M4Raw RSS coil combination, kept as the oracle for what the loader delivers."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def reference_coils(reps: Sequence[torch.Tensor]) -> torch.Tensor:
    """Each slice's phase-reference coil for one sample: ``(Slices,)`` long.

    The coil with the most k-space energy (Parseval: image L2 energy) summed over the
    INPUT repetitions only, ties to the lowest index, so no target repetition reaches
    the input's phase reference. It is computed per slice, and the input and every
    target share it.
    """
    if not reps:
        raise ValueError("[M4Raw] reference_coils received no repetitions.")
    per_rep = [torch.view_as_real(r).square().sum(dim=(-3, -2, -1)) for r in reps]
    energy = torch.stack(per_rep).sum(dim=0)  # (S, C)
    return energy.argmax(dim=1)


def rss_combine(kspace: torch.Tensor, ref_coils: torch.Tensor) -> torch.Tensor:
    """Phase-preserving coil combination -> single virtual coil k-space.

    The legacy implementation did ``fft2c(|rss|)`` after coil-RSS magnitude,
    which silently throws phase away. Taking the FFT of a real-valued
    image yields Hermitian-symmetric k-space, so any downstream ``ifft2c``
    on it produces a centro-symmetric magnitude image — visually a
    "doubled brain" (the brain superimposed with its 180°-rotated copy).
    That regression is what this function is now hardened against; see
    findings booklet 2026-05-06 and CLAUDE.md #9 (no silent fallbacks).

    The fix combines coils with phase from the highest-energy coil as
    reference (poor man's adaptive coil combine):

      I_combined(x) = |I(x)|_rss * exp(j * angle(I_ref(x)))

    where I_ref is the slice's coil named by ``ref_coils``, chosen once per
    sample by :func:`reference_coils`. This preserves the genuine
    non-Hermitian structure of the underlying complex image so the resulting
    k-space is NOT Hermitian-symmetric and ``ifft2c`` round-trips cleanly.

    Args:
        kspace: Complex tensor of shape ``(Slices, Coils, H, W)``.
        ref_coils: ``(Slices,)`` long tensor, the reference coil of each slice.

    Returns:
        Complex tensor of shape ``(Slices, H, W)`` -- single virtual coil.
    """
    s, c, h, w = kspace.shape
    if ref_coils.shape != (s,) or ref_coils.dtype != torch.long:
        raise ValueError(
            f"[M4Raw] ref_coils must be a long tensor of shape ({s},), got "
            f"{tuple(ref_coils.shape)} {ref_coils.dtype}."
        )
    ks = kspace.reshape(s * c, h, w)
    images = ifft2c(ks).reshape(s, c, h, w)  # (S, C, H, W) complex

    index = ref_coils.to(images.device).view(s, 1, 1, 1).expand(s, 1, h, w)
    ref_phase = torch.angle(images.gather(1, index))  # (S, 1, H, W)

    rss_mag = torch.sqrt((images.abs() ** 2).sum(dim=1, keepdim=True) + 1e-12)
    combined = rss_mag * torch.exp(1j * ref_phase.to(rss_mag.dtype))
    return fft2c(combined.squeeze(1))
