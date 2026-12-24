"""2-D variable-density Bernoulli sampling (D4) on spectramr_io. Radial spokes (D5) live in
``native_kernels``."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)


@native_axis("vd_undersamp", domain=NativeDomain.COMPLEX)
def degrade_variable_density_2d(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    R_max: float = 8.0,  # noqa: N803
    alpha: float = 3.0,
) -> torch.Tensor:
    r"""D4 (2-D): Bernoulli sampling of ``(ky, kx)`` points, ``R`` from 1 to ``R_max``.

    :math:`p(k) \propto (1 + \|k\|)^{-\alpha}`, rescaled so the expected kept fraction is
    :math:`1/R` (issue #246), the 5 x 5 DC block included. For Cartesian acquisitions see
    :func:`degrade_variable_density_cartesian`.
    """
    return call_native("vd_undersamp", x, theta, seed, R_max=R_max, alpha=alpha)


# Back-compatibility alias: the old name still resolves.
degrade_variable_density_undersampling = degrade_variable_density_2d
