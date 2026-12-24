"""Coil self-consistency projection between reverse calls (Algorithm E, SPIRiT).

Each receive coil sees the same object through a smooth sensitivity, so every coil's
k-space is a short convolution ``G`` of all coils' neighbouring samples. Per estimate ``p``
the ``spirit`` solver of ``spectramr_io`` returns

.. math::

    \\operatorname*{arg\\,min}_{k} \\; \\lVert (G - I)\\, k \\rVert^2
        + w \\, \\lVert k - p \\rVert^2

over the unmeasured bins, with ``G`` fitted on the measured centre and the measured bins held
at their data-consistency values. The solver, its kernels and its CPU and CUDA kernels are the
library's. The second term makes the answer unique: from the measured bins alone four coils
do not determine the missing ones past R = 2, and the plain solve gets worse as it converges.

Gradient: the solver carries none, so training passes the loss gradient straight through the
correction ``k - p``, as joint TV does. The map is the proximal operator of a quadratic, whose
Jacobian is positive semi-definite, so that direction still descends.

Cost: each call refits ``G`` and makes the host wait for the device while the library checks
its inputs, also in training; the library has no call that prepares a measurement once.

Energy: the projection moves values but bounds nothing, so the loop's bound
(``reverse_hooks.bound_estimate``) runs after it. Everything here is LINEAR complex k-space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from spectramr_io import solvers

from spectramr.models.diffusion.reverse_domain import linear_kspace, straight_through
from spectramr.models.diffusion.reverse_envelope import per_coefficient_support
from spectramr.models.diffusion.reverse_integrity import ReverseIntegrityError

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion

#: Kernel extent (ky, kx): the 5-line core of the R = 32 mask calibrates 3 lines, not 5.
KERNEL = (3, 5)
#: ``w``, against a consistency operator of order 1. On M4Raw, 1 corrects large errors as well
#: and moves an exact estimate twice as far (docs/explanation/kspace_reverse_processes.md, E).
PRIOR_WEIGHT = 3.0
#: CG iterations, all of them run on CUDA. The system's condition is at most
#: ``1 + ||G - I||^2 / w``; on M4Raw 8 end within 2e-6 of the converged answer.
MAX_ITER = 8
#: How a solve may end: ``no_signal`` is a slice with nothing measured, which stays as it is.
_ENDED = frozenset({"converged", "max_iter", "no_signal"})


def build_spirit(
    sampler: PhysicsInformedColdDiffusion,
    measurement: Tensor,
    obs: Tensor,
    *,
    sync_checks: bool = True,
) -> Callable[..., Tensor]:
    """Return the per-estimate projector for ``measurement``'s support.

    The library refuses a centre too small to calibrate on, whatever ``sync_checks`` says (the
    projector signature).
    """
    log_scaled = sampler.kspace_log_scaled
    with torch.no_grad(), torch.autocast(device_type=measurement.device.type, enabled=False):
        y = linear_kspace(measurement.float(), log_scaled=log_scaled).to(torch.complex64)
        support = per_coefficient_support(obs, measurement) > 0
        # A line counts as measured where every coil has it.
        mask = support.all(dim=-3).to(torch.float32).expand(y.shape[0], *y.shape[-2:]).contiguous()

    @torch.no_grad()
    def correction(data: Tensor, *, where: str) -> Tensor:
        solved = solvers.solve(
            "spirit",
            y,
            mask=mask,
            arrays={"prior": data.detach()},
            prior_weight=PRIOR_WEIGHT,
            window_h=KERNEL[0],
            window_w=KERNEL[1],
            max_iter=MAX_ITER,
        )
        if sampler.integrity_check != "off" and not _ENDED.issuperset(solved.status()):
            raise ReverseIntegrityError(
                "projection_residual", f"{where}: spirit ended as {solved.status()}"
            )
        return solved.outputs["kspace"] - data

    return straight_through(correction, log_scaled=log_scaled)


__all__ = ["KERNEL", "MAX_ITER", "PRIOR_WEIGHT", "build_spirit"]
