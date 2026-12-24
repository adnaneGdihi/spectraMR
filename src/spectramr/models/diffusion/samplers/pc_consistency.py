r"""The data-consistency steps :class:`PCSamplerConsistency` applies after every update.

``grid_real`` blends the measured bins of a real single-channel image into its k-space and
keeps the real part (the projection experiment_72 runs). ``sense_complex`` takes one
Landweber step on :math:`\tfrac12\lVert A x - y\rVert^2` with :math:`A = M F S`,

.. math::

    x \leftarrow x + \frac{w}{L}\, A^H (y - A x), \qquad L = \max_r \textstyle\sum_c |S_c(r)|^2,

on a complex image held as ``[Re, Im]`` channels. It is not a projection: :math:`A A^H \neq M`
because :math:`S S^H \neq I`, so the measured bins are pinned afterwards by the caller.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator

__all__ = ["PC_CONSISTENCY", "GridRealConsistency", "SenseComplexConsistency", "pc_consistency"]


class GridRealConsistency:
    """``k <- k + w m (y - k)`` on ``fft2c(x)``; the real part of the result is kept."""

    #: Langevin step from batch-averaged norms, as the reference sampler and experiment_72.
    per_sample_step: ClassVar[bool] = False

    def __init__(self, measurement: Tensor, mask: Tensor, weight: float, maps: None = None) -> None:
        if maps is not None:
            raise ValueError(
                "consistency='grid_real' projects a single real image and reads no coil maps; "
                "use consistency='sense_complex' for a multi-coil measurement."
            )
        self.measurement = measurement
        self.weighted_mask = weight * mask

    def __call__(self, x: Tensor) -> Tensor:
        k = fft2c(x)
        k = k + self.weighted_mask * (self.measurement - k)
        return ifft2c(k).real.to(x.dtype)


class SenseComplexConsistency:
    """One Landweber step of size ``w / L`` toward ``M F S x = y``; ``x`` is ``[B, 2, H, W]``."""

    #: Langevin step from each sample's own norms, so a slice never depends on its batch-mates.
    per_sample_step: ClassVar[bool] = True

    def __init__(
        self, measurement: Tensor, mask: Tensor, weight: float, maps: Tensor | None
    ) -> None:
        if maps is None:
            raise ValueError(
                "consistency='sense_complex' needs the coil maps (sample(..., maps=...))."
            )
        if not torch.is_complex(maps):
            raise TypeError(
                f"consistency='sense_complex' needs complex coil maps, got {maps.dtype}."
            )
        self.measurement = measurement.to(torch.complex64)
        self.operator = MulticoilEIOperator(
            maps.to(torch.complex64), mask, where="at the pc_sampler_consistency SENSE step"
        )
        # Per-sample L, so one slice's maps never shrink another slice's step.
        lipschitz = maps.abs().pow(2).sum(dim=1, keepdim=True).amax(dim=(-2, -1), keepdim=True)
        self.step = weight / lipschitz.clamp_min(torch.finfo(torch.float32).tiny).float()

    def __call__(self, x: Tensor) -> Tensor:
        residual = self.measurement - self.operator.forward(x.float())
        update = self.operator.adjoint(residual)
        return (x + self.step * torch.cat([update.real, update.imag], dim=1)).to(x.dtype)


#: ``consistency=`` name -> step. The caller chooses: each seam has exactly one legal value.
PC_CONSISTENCY: dict[str, type[GridRealConsistency] | type[SenseComplexConsistency]] = {
    "grid_real": GridRealConsistency,
    "sense_complex": SenseComplexConsistency,
}


def pc_consistency(name: str) -> type[GridRealConsistency] | type[SenseComplexConsistency]:
    """The step class registered under ``name``; raise on any other name."""
    if name not in PC_CONSISTENCY:
        raise ValueError(f"consistency={name!r}; registered: {sorted(PC_CONSISTENCY)}.")
    return PC_CONSISTENCY[name]
