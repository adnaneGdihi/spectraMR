r"""The regularised quadratic form behind the unobservable-error and output-fraction metrics.

With :math:`G = S_w^{H} F^{H} M_{\text{eff}} F S_w` (whitened unit maps :math:`S_w`, ``fft2c``/
``ifft2c``, binary effective mask), :func:`solve_quadratic` solves :math:`(G+\lambda I)x = u`
by CG from zero for a fixed iteration count and returns :math:`\mathrm{Re}\langle u, x\rangle`
beside the relative residual. ``unobservable_fractions`` (error) and
``unobservable_output_fraction`` (output) both read it, so there is one solve and one operator.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["solve_quadratic", "unobservable_quadratic"]


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a.conj() * b).real.sum((-2, -1), keepdim=True)


def _cg(
    gram: Callable[[Tensor], Tensor], rhs: Tensor, lam: Tensor, iterations: int
) -> tuple[Tensor, Tensor]:
    """``(x, ||r||/||b||)`` after ``iterations`` CG steps on ``(G + lam I) x = rhs`` from 0."""
    tiny = torch.finfo(rhs.real.dtype).tiny
    x = torch.zeros_like(rhs)
    r, p = rhs, rhs
    rs = _dot(r, r)
    rs0 = rs
    for _ in range(iterations):
        ap = gram(p) + lam * p
        alpha = rs / _dot(p, ap).clamp_min(tiny)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = _dot(r, r)
        p = r + (rs_new / rs.clamp_min(tiny)) * p
        rs = rs_new
    return x, (rs / rs0.clamp_min(tiny)).sqrt()[..., 0, 0]


def solve_quadratic(
    rhs: Tensor, white: Tensor, observed: Tensor, lam: Tensor, iterations: int
) -> tuple[Tensor, Tensor]:
    """``(Re<u, (G+lam I)^-1 u>, relative residual)``, both ``[..., B]``, for ``rhs [..., B, H, W]``.

    ``lam`` is ``[B]``; Cost class: per validation batch on device, ``iterations`` CG steps of
    2C FFTs per rhs (all leading rhs share each FFT).
    """

    def gram(u: Tensor) -> Tensor:
        return (white.conj() * ifft2c(observed * fft2c(white * u[..., :, None, :, :]))).sum(-3)

    x, residual = _cg(gram, rhs, lam[:, None, None], iterations)
    return (rhs.conj() * x).real.flatten(-2).sum(-1), residual


def unobservable_quadratic(
    u: Tensor, white: Tensor, observed: Tensor, lam: Tensor, iterations: int
) -> Tensor:
    """``Re<u, (G + lam I)^-1 u>`` per sample ``[B]``; ``u`` ``[B, H, W]``, ``white`` ``[B, C, H, W]``.

    ``observed`` is the real plane ``[B, 1, H, W]``. Cost class: per validation batch on device.
    """
    return solve_quadratic(u, white, observed, lam, iterations)[0]
