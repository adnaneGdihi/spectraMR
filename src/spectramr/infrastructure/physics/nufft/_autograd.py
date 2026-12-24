"""Autograd for the NUFFT owner (``nufft_ops``): each direction's backward is the other direction.

``y = s A x`` gives ``dL/dx = s A^H g``; ``x = s A^H (w y)`` gives ``dL/dy = s w A g`` (torch's
complex convention, the conjugate Wirtinger gradient). No tensor is saved but the trajectory and
the weights, which never take a gradient here (``nufft_omega_grad`` owns trajectory gradients).
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from spectramr.infrastructure.physics.nufft._types import NufftBackend


def _items(traj: Tensor, *data: Tensor) -> Iterator[tuple[Tensor, ...]]:
    """Per-trajectory views: the whole call for ``(2, M)``, one per batch item for ``(B, 2, M)``."""
    if traj.dim() == 2:
        yield (traj, *data)
    else:
        for b in range(traj.shape[0]):  # the kernel plans one trajectory per call
            yield (traj[b], *(d[b] for d in data))


def _plain(t: Tensor) -> Tensor:
    return t.detach().resolve_conj().contiguous()


def forward_raw(be: NufftBackend, x: Tensor, k: Tensor, scale: float) -> Tensor:
    out = torch.empty((*x.shape[:-2], k.shape[-1]), dtype=torch.complex64, device=x.device)
    for ki, xi, oi in _items(k, x, out):
        be.forward(xi, ki, oi)
    if scale != 1.0:
        out.mul_(scale)
    return out


def adjoint_raw(
    be: NufftBackend, y: Tensor, k: Tensor, wt: Tensor | None, hw: tuple[int, int], scale: float
) -> Tensor:
    if wt is not None and scale != 1.0:
        wt, scale = wt * scale, 1.0  # the (M,) weights absorb the scale; no pass over the image
    out = torch.empty((*y.shape[:-1], *hw), dtype=torch.complex64, device=y.device)
    for ki, yi, oi in _items(k, y, out):
        be.adjoint(yi, ki, oi, wt)
    if scale != 1.0:
        out.mul_(scale)
    return out


class Nufft2(Function):
    """``s A x``; backward ``s A^H g``."""

    @staticmethod
    def forward(ctx, x: Tensor, k: Tensor, be: NufftBackend, scale: float) -> Tensor:  # type: ignore[override]
        ctx.be, ctx.scale, ctx.hw = be, scale, (x.shape[-2], x.shape[-1])
        ctx.save_for_backward(k)
        return forward_raw(be, _plain(x), k, scale)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: Tensor):  # type: ignore[override]
        (k,) = ctx.saved_tensors
        return adjoint_raw(ctx.be, _plain(g), k, None, ctx.hw, ctx.scale), None, None, None


class Nufft2Adjoint(Function):
    """``s A^H (w y)``; backward ``s w A g``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        y: Tensor,
        k: Tensor,
        wt: Tensor | None,
        hw: tuple[int, int],
        be: NufftBackend,
        scale: float,
    ) -> Tensor:
        ctx.be, ctx.scale = be, scale
        ctx.save_for_backward(k, wt)
        return adjoint_raw(be, _plain(y), k, wt, hw, scale)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: Tensor):  # type: ignore[override]
        k, wt = ctx.saved_tensors
        gy = forward_raw(ctx.be, _plain(g), k, ctx.scale)
        if wt is not None:
            gy.mul_(wt)
        return gy, None, None, None, None, None
