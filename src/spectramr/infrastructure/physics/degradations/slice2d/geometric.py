"""2-D geometric kernels on spectramr_io: low-frequency warp (D20) and gradient non-linearity (D21)."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)


@native_axis("geometric_warp", domain=NativeDomain.COMPLEX)
def degrade_geometric_warp(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_amplitude_px: float = 16.0,
    n_modes: int = 5,
) -> torch.Tensor:
    """D20 — Low-frequency geometric warp via random Fourier modes.

    Mimics registration error / motion residue via a smooth bilinear
    deformation. The mode sum is normalised so the peak displacement magnitude
    is exactly ``theta * max_amplitude_px`` pixels for every seed and grid size.
    """
    return call_native(
        "geometric_warp", x, theta, seed, max_amplitude_px=max_amplitude_px, n_modes=n_modes
    )


@native_axis("gradient_nonlinearity", domain=NativeDomain.COMPLEX)
def _delegate_gradient_nl(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_severity: float = 7e-5,
    severity: float | None = None,
) -> torch.Tensor:
    """D21: order 2..3 polynomial warp at ``theta * max_severity``, or at ``severity`` itself."""
    given = {} if severity is None else {"severity": severity}
    return call_native("gradient_nonlinearity", x, theta, seed, max_severity=max_severity, **given)
