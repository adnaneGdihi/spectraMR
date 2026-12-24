"""Complex magnitude of interleaved real/imaginary k-space channels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor


def paired_magnitude(x: Tensor, eps: float = 1e-8) -> Tensor:
    """TRUE complex modulus of k-space held as interleaved real/imag channels.

    Real-stacked complex k-space in this codebase is INTERLEAVED —
    ``[Re0, Im0, Re1, Im1, ...]`` — which is the layout the generator itself
    parses with ``x[:, 0::2]`` / ``x[:, 1::2]`` before every ``fft2c``
    (``kspace_cold_diffusion_generator`` lines ~1532 and ~3129, the latter only
    ~75 lines above the training-path clamp this helper now feeds).

    ``Tensor.abs()`` on that layout is the ELEMENTWISE absolute value, i.e.
    ``max(|Re|, |Im|)``-ish per channel rather than ``sqrt(Re^2 + Im^2)`` per
    coefficient. It therefore UNDER-READS the true modulus by up to sqrt(2) (at
    ``|Re| == |Im|``) and by 1.07x on real M4Raw data even away from that
    diagonal — which is why a clamp built on it admits ``sqrt(2) * ratio``
    instead of ``ratio`` and rotates phase toward the diagonal (issue #1281).

    Args:
        x: ``[..., C, H, W]``. Complex dtype is returned as ``x.abs()``
            unchanged (already the true modulus). Real dtype is read as
            ``C // 2`` interleaved pairs.
        eps: unused; accepted so callers can pass their local epsilon
            uniformly alongside the clamp helper below.

    Returns:
        ``[..., C // 2, H, W]`` for real input (one modulus per complex
        coefficient), ``[..., C, H, W]`` for complex input.

    Raises:
        ValueError: odd channel count on a real tensor — the interleaved
            reading is then undefined. Mirrors the existing loud refusal at
            ``kspace_cold_diffusion_generator`` line ~1518 (CLAUDE.md #9)
            rather than silently degrading to the elementwise reading.
    """
    if torch.is_complex(x):
        return x.abs()
    return torch.sqrt(paired_squared_magnitude(x))


def paired_squared_magnitude(x: Tensor) -> Tensor:
    """``|z|^2`` per complex coefficient, on the layout :func:`paired_magnitude` reads.

    The squared modulus is smooth at zero and the modulus is not: the gradient of
    ``sqrt`` there is infinite. A term that needs a floored modulus on a
    gradient-carrying tensor therefore floors THIS and takes the root afterwards.

    Args:
        x: ``[..., C, H, W]``, complex or interleaved real-stacked.

    Returns:
        ``[..., C // 2, H, W]`` for real input, ``[..., C, H, W]`` for complex.

    Raises:
        ValueError: fewer than 3 dims, or an odd channel count on a real tensor.
    """
    if torch.is_complex(x):
        return x.real * x.real + x.imag * x.imag
    if x.dim() < 3:
        raise ValueError(f"paired_magnitude expects at least [C, H, W], got {tuple(x.shape)}.")
    c = x.shape[-3]
    if c % 2 != 0:
        raise ValueError(
            "paired_magnitude: interleaved Re/Im layout requires an even channel "
            f"count but got {tuple(x.shape)} (C={c}). A real-stacked complex "
            "k-space tensor always has C = 2 * n_coils."
        )
    re = x[..., 0::2, :, :]
    im = x[..., 1::2, :, :]
    return re * re + im * im


def paired_complex(x: Tensor) -> Tensor:
    """Complex view of k-space held as interleaved real/imag channels.

    Same ``[Re0, Im0, Re1, Im1, ...]`` convention and the same refusal on an odd
    channel count as :func:`paired_magnitude`, which is the reference for both;
    ``paired_complex(x).abs()`` and ``paired_magnitude(x)`` agree by
    construction and a unit test pins that. Kept separate rather than folded
    into one helper because the magnitude path runs inside the reverse loop and
    must not allocate a complex tensor it would immediately discard.

    Phase-sensitive diagnostics need the argument, not just the modulus, so they
    cannot be served by ``paired_magnitude``.

    Args:
        x: ``[..., C, H, W]``. Complex dtype is returned unchanged; real dtype
            is read as ``C // 2`` interleaved pairs.

    Returns:
        ``[..., C // 2, H, W]`` complex for real input, ``x`` for complex input.

    Raises:
        ValueError: fewer than 3 dims, or an odd channel count on a real tensor.
    """
    if torch.is_complex(x):
        return x
    if x.dim() < 3:
        raise ValueError(f"paired_complex expects at least [C, H, W], got {tuple(x.shape)}.")
    c = x.shape[-3]
    if c % 2 != 0:
        raise ValueError(
            "paired_complex: interleaved Re/Im layout requires an even channel "
            f"count but got {tuple(x.shape)} (C={c}). A real-stacked complex "
            "k-space tensor always has C = 2 * n_coils."
        )
    return torch.complex(x[..., 0::2, :, :], x[..., 1::2, :, :])
