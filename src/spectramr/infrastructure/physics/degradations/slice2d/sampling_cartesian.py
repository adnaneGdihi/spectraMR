"""2-D Cartesian sampling kernels on spectramr_io: PE-line (D3), variable-density lines (D4b),
k-space truncation (D9) and partial Fourier (D24)."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)


@native_axis("cartesian_undersamp", domain=NativeDomain.COMPLEX)
def degrade_cartesian_undersampling(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    R_max: float = 8.0,  # noqa: N803
    center_fraction: float = 0.08,
) -> torch.Tensor:
    """D3: Cartesian phase-encode (``H``, dim -2) line undersampling, ``R`` from 1 to ``R_max``.

    Exactly ``round(H / R)`` lines are acquired, the centre band included (issue #246); past
    ``R = 1/center_fraction`` the band takes the whole budget.
    """
    return call_native(
        "cartesian_undersamp", x, theta, seed, R_max=R_max, center_fraction=center_fraction
    )


@native_axis("vd_cartesian", domain=NativeDomain.COMPLEX)
def degrade_variable_density_cartesian(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    R_max: float = 8.0,  # noqa: N803
    alpha: float = 3.0,
    center_fraction: float = 0.08,
) -> torch.Tensor:
    r"""D4b: variable-density Cartesian sampling of whole phase-encode (``H``, dim -2) lines.

    The outer lines are drawn without replacement with :math:`p(k_y) \propto (1 + |k_y|)^{-\alpha}`,
    at the same line budget as D3 (issue #246).
    """
    return call_native(
        "vd_cartesian", x, theta, seed, R_max=R_max, alpha=alpha, center_fraction=center_fraction
    )


@native_axis("partial_fourier", domain=NativeDomain.COMPLEX)
def degrade_partial_fourier(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    min_fraction: float = 0.625,
    axis: str = "ky",
) -> torch.Tensor:
    """D24: partial-Fourier acquisition, the high-index end of ``axis`` zeroed.

    The kept fraction runs from 1 (``theta = 0``) to ``min_fraction`` (``theta = 1``);
    ``axis`` is ``ky`` (phase encode, dim -2) or ``kx`` (readout, dim -1).
    """
    return call_native("partial_fourier", x, theta, seed, min_fraction=min_fraction, axis=axis)


@native_axis("gibbs", domain=NativeDomain.COMPLEX)
def _delegate_gibbs(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    min_truncation_radius: float = 0.085,
    truncation_fraction: float | None = None,
) -> torch.Tensor:
    """D9: keep k-space inside the radius ``1 - theta (1 - min_truncation_radius)`` (issue #246).

    ``truncation_fraction`` is that radius itself and excludes a changed ``min_truncation_radius``.
    """
    given = {} if truncation_fraction is None else {"truncation_fraction": truncation_fraction}
    return call_native(
        "gibbs", x, theta, seed, min_truncation_radius=min_truncation_radius, **given
    )
