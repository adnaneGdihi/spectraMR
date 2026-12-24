"""The k-space downsample / zero-pad adjoint pair of SPEC-LIFECYCLE-001 D8.

``D = crop`` of the centred k-space and ``D^H = zero_pad``; with the orthonormal ``fft2c`` the
image-space pair is ``ifft2c . D . fft2c``. Both use the offset ``N // 2 - n // 2``, so the
retained block is centred on the DC sample and the pair is exactly adjoint.
"""

from collections.abc import Callable

import torch
from torch import Tensor

__all__ = ["adjoint_dot_test", "kspace_downsample", "zero_pad"]


def _offsets(big: tuple[int, int], small: tuple[int, int]) -> tuple[int, int]:
    return big[0] // 2 - small[0] // 2, big[1] // 2 - small[1] // 2


def kspace_downsample(kspace: Tensor, size: tuple[int, int]) -> Tensor:
    """Keep the central ``size`` block of centred k-space ``(..., H, W)``.

    REQ-ID: D8. Cost class: per sample, on device, one slice view (a view, no copy).

    Raises:
        ValueError: ``size`` larger than the input, or smaller than 1, on either axis.
    """
    full = (kspace.shape[-2], kspace.shape[-1])
    if min(size) < 1 or size[0] > full[0] or size[1] > full[1]:
        raise ValueError(f"cannot keep a {tuple(size)} block of a {full} k-space.")
    oh, ow = _offsets(full, size)
    return kspace[..., oh : oh + size[0], ow : ow + size[1]]


def zero_pad(kspace: Tensor, size: tuple[int, int]) -> Tensor:
    """Embed centred k-space ``(..., h, w)`` in zeros of shape ``size``; the adjoint of the crop.

    REQ-ID: D8. Cost class: per sample, on device, one allocation and one slice copy.

    Raises:
        ValueError: ``size`` smaller than the input on either axis.
    """
    small = (kspace.shape[-2], kspace.shape[-1])
    if size[0] < small[0] or size[1] < small[1]:
        raise ValueError(f"cannot embed a {small} k-space in a smaller {tuple(size)} grid.")
    oh, ow = _offsets(size, small)
    out = kspace.new_zeros((*kspace.shape[:-2], size[0], size[1]))
    out[..., oh : oh + small[0], ow : ow + small[1]] = kspace
    return out


def adjoint_dot_test(
    op: Callable[[Tensor], Tensor],
    adjoint: Callable[[Tensor], Tensor],
    x_shape: tuple[int, ...],
    y_shape: tuple[int, ...],
    *,
    generator: torch.Generator,
) -> float:
    """``|<Dx, y> - <x, D^H y>| / max(|<Dx, y>|, |<x, D^H y>|)`` on seeded complex Gaussians.

    REQ-ID: D8. Cost class: host-side once per test or witness, two inner products in
    complex128 (one deliberate sync to return a float).
    """

    def draw(shape: tuple[int, ...]) -> Tensor:
        re = torch.randn(shape, generator=generator, dtype=torch.float64)
        im = torch.randn(shape, generator=generator, dtype=torch.float64)
        return torch.complex(re, im)

    x, y = draw(x_shape), draw(y_shape)
    lhs = torch.vdot(op(x).flatten(), y.flatten())
    rhs = torch.vdot(x.flatten(), adjoint(y).flatten())
    return float((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()))
