r"""Soft Leray projection: the divergence-penalised velocity field, on the metric's own operator.

For a measured velocity :math:`v_0` the field that minimises

.. math::

    J(v) = \lambda\,\lVert D v \rVert^2 + \lVert v - v_0 \rVert^2

solves :math:`(I + \lambda D^{T} D)\,v = v_0`. :math:`D v = \sum_j \partial_j v_j / h_j` is
exactly the divergence the flow metrics grade (``torch.gradient``: central differences inside,
one-sided at the faces), so the projection and the metric agree about the boundary. A Fourier
solve would assume a periodic grid, and the phantom's vessels cross the grid faces: it raised
the divergence of the clean truth. The system is symmetric positive definite with condition
number at most :math:`\kappa = 1 + \lambda\,(\sqrt3\,\sum_i 1/h_i)^2`, so a number of
conjugate-gradient steps fixed from :math:`\kappa` and the tolerance (no convergence test, hence
no host sync) solves it; the adjoint comes from ``vjp``.

**The bound.** One axis of ``torch.gradient`` has rows of absolute sum at most :math:`2/h` (the
one-sided face rows) and columns at most :math:`1.5/h`, so by the Schur test its norm is at most
:math:`\sqrt{3}/h`; the sum over axes bounds :math:`\lVert D\rVert`. Power iteration gives
:math:`\lVert D^T D\rVert` of 1.71, 3.67 and 10.3 at (2, 2, 2), (2.5, 1, 1.5) and (1.5, 0.7, 0.7)
mm, against bounds 6.75, 12.8 and 37.3.

``weight_mm2`` is :math:`\lambda` in mm^2; at 0 the result is the input. A larger :math:`\lambda`
approaches the exact Leray projection at a cost of :math:`O(\sqrt{\lambda})` steps, and a
:math:`\lambda` that needs more than ``MAX_CG_STEPS`` raises instead of stopping early.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch.func import vjp

__all__ = ["MAX_CG_STEPS", "TOLERANCE", "cg_steps", "soft_leray_projection"]

_RANK = 3

#: Relative energy-norm error the step count is sized for.
TOLERANCE = 1e-4

#: Refusal threshold: beyond it the weight is too stiff for this solver, and stopping early would
#: return a field that is not the minimiser the caller asked for.
MAX_CG_STEPS = 2000

_SCHUR_NORM = math.sqrt(3.0)


def cg_steps(weight_mm2: float, spacing_mm: Sequence[float]) -> int:
    """CG steps for ``TOLERANCE`` from ``kappa <= 1 + weight * (sqrt(3) * sum 1/h)^2``.

    The error of CG after ``k`` steps is at most ``2 exp(-2k / sqrt(kappa))`` of the initial one.
    Plain Python floats: no device read.
    """
    kappa = 1.0 + weight_mm2 * (_SCHUR_NORM * sum(1.0 / h for h in spacing_mm)) ** 2
    steps = math.ceil(0.5 * math.sqrt(kappa) * math.log(2.0 / TOLERANCE))
    if steps > MAX_CG_STEPS:
        raise ValueError(
            f"weight_mm2={weight_mm2} at voxel size {tuple(spacing_mm)} mm needs {steps} CG "
            f"steps (condition bound {kappa:.3g}), above the cap of {MAX_CG_STEPS}; lower the "
            "weight."
        )
    return steps


def _divergence(velocity: torch.Tensor, inv_spacing: torch.Tensor) -> torch.Tensor:
    """``sum_j d v_j / d x_j`` with the metric's ``torch.gradient`` (per mm)."""
    axes = (velocity.ndim - 3, velocity.ndim - 2, velocity.ndim - 1)
    return sum(
        torch.gradient(velocity[:, j], dim=axes[j] - 1)[0] * inv_spacing[j] for j in range(_RANK)
    )


def soft_leray_projection(
    velocity: torch.Tensor, spacing_mm: Sequence[float], weight_mm2: float
) -> torch.Tensor:
    """``argmin_v  weight * ||div v||^2 + ||v - velocity||^2``, ``[B, 3, *extra, X, H, W]``.

    Component ``i`` is the velocity along spatial axis ``i`` (the last three axes); axes
    between the component axis and the spatial ones (cardiac frames) are projected
    independently. ``spacing_mm`` is the voxel size in mm, three Python floats in the same order.

    Raises:
        ValueError: fewer than three components or spacings, a non-positive weight, or a weight above the step cap; the
            divergence of a field with an unobserved component is not defined.
    """
    if weight_mm2 <= 0.0:
        raise ValueError(f"weight_mm2 must be > 0, got {weight_mm2}.")
    if velocity.ndim < _RANK + 2 or velocity.shape[1] != _RANK or len(spacing_mm) != _RANK:
        raise ValueError(
            f"soft_leray_projection needs [B, {_RANK}, ..., X, H, W] and {_RANK} voxel sizes; "
            f"got velocity {tuple(velocity.shape)} and spacing {tuple(spacing_mm)}."
        )
    steps = cg_steps(weight_mm2, spacing_mm)
    inv_spacing = torch.tensor([1.0 / h for h in spacing_mm], device=velocity.device)
    b = velocity.float()
    _, adjoint = vjp(lambda v: _divergence(v, inv_spacing), b)

    def normal(v: torch.Tensor) -> torch.Tensor:
        return v + weight_mm2 * adjoint(_divergence(v, inv_spacing))[0]

    x = b.clone()
    r = b - normal(x)
    p = r.clone()
    rs = (r * r).sum()
    tiny = torch.finfo(torch.float32).tiny
    for _ in range(steps):
        ap = normal(p)
        alpha = rs / (p * ap).sum().clamp_min(tiny)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = (r * r).sum()
        p = r + (rs_new / rs.clamp_min(tiny)) * p
        rs = rs_new
    return x.to(velocity.dtype)
