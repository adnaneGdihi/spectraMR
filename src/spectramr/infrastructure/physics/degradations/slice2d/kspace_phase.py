"""2-D k-space phase kernels on spectramr_io: eddy (D14), concomitant phase (D23), I/Q ghost (D25).
D8 and D26 live in ``native_kernels``."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)


@native_axis("iq_ghost", domain=NativeDomain.COMPLEX)
def degrade_iq_ghost(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_dc_offset: float = 0.20,
    max_iq_imbalance: float = 0.35,
) -> torch.Tensor:
    """Quadrature-receiver ghost: a central DC spike plus a conjugate mirror of the image.

    One DC and one I/Q gain are drawn per call and shared by every sample and coil.
    """
    return call_native(
        "iq_ghost", x, theta, seed, max_dc_offset=max_dc_offset, max_iq_imbalance=max_iq_imbalance
    )


@native_axis("concomitant_phase", domain=NativeDomain.COMPLEX)
def degrade_concomitant_phase(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    b0_T: float = 0.3,  # noqa: N803
    max_gradient_mT_per_m: float = 30.0,  # noqa: N803
    voxel_size_mm: float = 1.0,
    duration_ms: float = 5.0,
) -> torch.Tensor:
    """Maxwell concomitant phase for a gradient of ``theta * max_gradient_mT_per_m``."""
    return call_native(
        "concomitant_phase", x, theta, seed,
        b0_T=b0_T, max_gradient_mT_per_m=max_gradient_mT_per_m,
        voxel_size_mm=voxel_size_mm, duration_ms=duration_ms,
    )  # fmt: skip


@native_axis("eddy", domain=NativeDomain.COMPLEX)
def _delegate_eddy(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    linear_phase_scale: float = 5.0,
    strength: float | None = None,
) -> torch.Tensor:
    """Eddy-current phase per PE line, ``pi (alpha u + beta u^2)``, ``alpha ~ N(0, s)``.

    ``s = theta * linear_phase_scale``, or ``strength`` itself when given; both together with a
    changed ``linear_phase_scale`` raise.
    """
    given = {} if strength is None else {"strength": strength}
    return call_native("eddy", x, theta, seed, linear_phase_scale=linear_phase_scale, **given)
