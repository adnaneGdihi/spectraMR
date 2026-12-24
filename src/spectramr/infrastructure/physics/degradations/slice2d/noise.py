"""2-D noise kernels on spectramr_io: complex Gaussian k-space noise (D1), Rician (D2), RF spikes (D15)."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)

__all__ = ["degrade_complex_gaussian_noise", "degrade_rician_noise"]


@native_axis("complex_gaussian", domain=NativeDomain.COMPLEX)
def degrade_complex_gaussian_noise(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    snr_max_db: float = 40.0,
    snr_min_db: float = 2.0,
) -> torch.Tensor:
    """D1: complex Gaussian k-space noise at a power SNR ramped from ``snr_max_db`` to ``snr_min_db``."""
    return call_native(
        "complex_gaussian", x, theta, seed, snr_max_db=snr_max_db, snr_min_db=snr_min_db
    )


@native_axis("rician", domain=NativeDomain.MAGNITUDE)
def degrade_rician_noise(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    sigma_max: float = 0.3,
) -> torch.Tensor:
    """D2: Rician noise on ``|x|``, ``sigma = theta * sigma_max`` times the image's own p99.

    At ``theta <= 0`` the input is returned as given (phase included); otherwise a real magnitude.
    """
    if float(theta) <= 0.0:
        return x
    return call_native("rician", x, theta, seed, sigma_max=sigma_max)


@native_axis("spike", domain=NativeDomain.COMPLEX)
def _delegate_spike(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_probability: float = 0.05,
    probability: float | None = None,
) -> torch.Tensor:
    """D15: RF spikes at k-space samples with probability ``theta * max_probability``.

    ``probability`` overrides that product and may not be combined with a changed ``max_probability``.
    """
    given = {} if probability is None else {"probability": probability}
    return call_native("spike", x, theta, seed, max_probability=max_probability, **given)
