"""Parameter tables and the Gaussian blob used by :class:`SyntheticLesionTransform`."""

from __future__ import annotations

import torch

# Canonical lesion parameter shifts (ms / unitless for rho).
_LESION_PRESETS: dict[str, dict[str, float]] = {
    "wmh": {"d_rho": 0.0, "d_t1": 0.0, "d_t2": 200.0},
    "stroke_acute": {"d_rho": 0.0, "d_t1": 400.0, "d_t2": 50.0},
    "tumour_core": {"d_rho": -0.2, "d_t1": 800.0, "d_t2": 400.0},
    "edema": {"d_rho": 0.05, "d_t1": 200.0, "d_t2": 300.0},
}

# Canonical 3T tissue parameters (ms / unitless).
_TISSUE_TABLE_3T: dict[str, dict[str, float]] = {
    "wm": {"rho": 0.65, "t1": 832.0, "t2": 79.6},
    "gm": {"rho": 0.78, "t1": 1331.0, "t2": 110.0},
    "csf": {"rho": 1.00, "t1": 4000.0, "t2": 2000.0},
    "background": {"rho": 0.0, "t1": 1.0, "t2": 1.0},
}


def _gaussian_blob_3d(
    shape: tuple[int, int, int],
    centre: tuple[float, float, float],
    radius: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a (X, Y, Z) Gaussian blob centred at ``centre``.

    The amplitude at distance r is ``exp(-r**2 / (2 * (radius/2)**2))``
    so ``radius`` is roughly the FWHM of the blob.
    """
    X, Y, Z = shape
    xs = torch.arange(X, device=device, dtype=dtype) - centre[0]
    ys = torch.arange(Y, device=device, dtype=dtype) - centre[1]
    zs = torch.arange(Z, device=device, dtype=dtype) - centre[2]
    xx = xs.view(-1, 1, 1)
    yy = ys.view(1, -1, 1)
    zz = zs.view(1, 1, -1)
    r2 = xx**2 + yy**2 + zz**2
    sigma = max(radius / 2.0, 1e-3)
    return torch.exp(-r2 / (2.0 * sigma**2))
