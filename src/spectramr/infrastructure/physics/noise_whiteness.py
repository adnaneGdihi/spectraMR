"""The noise whiteness report of SPEC-LIFECYCLE-001 D5: is prewhitened noise white across coils and k-space?"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class WhitenessReport:
    """``coil_covariance_deviation = ||C_hat - I||_F / sqrt(C)``; lag-1 k-space autocorrelation."""

    coil_covariance_deviation: float
    lag1_autocorrelation: float
    n_samples: int


def noise_whiteness_report(noise: Tensor) -> WhitenessReport:
    """Report how white complex noise ``[..., C, H, W]`` is, after whitening.

    The coil covariance is the sample mean ``E[n n^H]`` over every other axis and is compared to the
    identity, so the noise must already be prewhitened to unit power. The lag-1 autocorrelation is the
    real part of the normalised product of neighbours along the last axis.

    Raises:
        ValueError: on real noise, fewer than three dimensions, or a lag axis shorter than 2.
    Cost class: host-side once per run, one covariance and one shifted product.
    """
    if not torch.is_complex(noise):
        raise ValueError(f"noise must be complex, got {noise.dtype}.")
    if noise.ndim < 3 or noise.shape[-1] < 2:
        raise ValueError(f"noise must be [..., C, H, W] with W >= 2, got {tuple(noise.shape)}.")
    z = noise.to(torch.complex128)
    coils = z.shape[-3]
    flat = z.movedim(-3, 0).reshape(coils, -1)
    cov = flat @ flat.conj().T / flat.shape[1]
    deviation = torch.linalg.norm(cov - torch.eye(coils, dtype=cov.dtype)) / coils**0.5
    lag1 = (z[..., :-1].conj() * z[..., 1:]).real.mean() / z.abs().pow(2).mean()
    return WhitenessReport(float(deviation), float(lag1), int(flat.shape[1]))
