r"""Difference-first reconstruction of two scans of one subject under one sampling mask.

With :math:`y_v=A x_v+n_v` and equal :math:`A`, the pair separates into the mean
:math:`(y_1+y_2)/2`, which holds the anatomy, and :math:`\Delta y=y_2-y_1`, which holds only the
change. A learned prior may act on the mean; the change gets an L1 solve and no learned prior:

.. math::  \hat d=\arg\min_d \tfrac12\lVert A d-\Delta y\rVert^2+\lambda\lVert\Psi d\rVert_1,
           \qquad \hat d_u=\hat d+A^H(\Delta y-A\hat d).

The second step is the debiased lasso [1] with the identity as approximate inverse. On fully sampled
data with unit coil maps it returns the matched filter :math:`A^H\Delta y`, whose gain is 1.

[1] A. Javanmard and A. Montanari, "Confidence intervals and hypothesis testing for high-dimensional
    regression," J. Mach. Learn. Res., vol. 15, pp. 2869-2909, 2014.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.physics.m4raw_noise import estimate_covariance_from_repetitions
from spectramr.infrastructure.physics.solver_layer import solver_layer

__all__ = ["PairDifference", "outer_covariance"]

#: Fraction of the half-width beyond which a bin counts as noise for the covariance.
_OUTER = 0.75


class PairDifference:
    """``pair(delta_y, measured=, maps=)`` returns the change as coil k-space on every bin."""

    def __init__(self, method: str, params: Mapping[str, Any], *, debias: bool = True) -> None:
        self.solver, self.debias = solver_layer(method, params=dict(params)), debias

    @torch.no_grad()
    def __call__(self, delta: Tensor, *, measured: Tensor, maps: Tensor) -> Tensor:
        """``delta`` ``[B, C, H, W]`` complex, ``measured`` ``[B, 1, H, W]``, unit ``maps``."""
        maps = maps.to(delta.dtype)
        d = self.solver(delta, mask=measured, maps=maps)
        if self.debias:
            residual = delta - sense_forward(d.unsqueeze(1), maps, measured)
            d = d + sense_adjoint(residual, maps, measured).squeeze(1)
        return sense_forward(d.unsqueeze(1), maps)


def outer_covariance(first: Tensor, second: Tensor, measured: Tensor) -> Tensor:
    """``[B, C, C]`` noise covariance of one visit, from the outer bins of the difference.

    The outer band holds almost no anatomy, so motion between the visits barely enters.
    """
    h, w = first.shape[-2:]
    y = torch.arange(h, device=first.device) - h // 2
    x = torch.arange(w, device=first.device) - w // 2
    outer = (y.abs() > _OUTER * h / 2)[:, None] | (x.abs() > _OUTER * w / 2)[None]
    return torch.stack(
        [
            estimate_covariance_from_repetitions(a[None], b[None], outer & (m[0] > 0))
            for a, b, m in zip(first, second, measured, strict=True)
        ]
    )
