r"""Calibrate one scan's coil maps, and fit its noise covariance, from that scan alone.

**The slice axis is the estimator's batch axis.** The per-group volume arrives
as ``(S, C, H, W)``; flattening it to ``(1, S*C, H, W)`` hands ESPIRiT ``S*C``
"coils" and a calibration matrix it rightly calls rank-deficient (#2322).

:func:`fit_scan_covariance` is ``spectramr_io``'s self-calibrated :math:`\Sigma_n` fit (the
coil null space of ESPIRiT, divided by the fraction of phase-encode columns it was fitted on);
the ``band`` and ``acs`` support policies and their errors are the extension's.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit
from spectramr.infrastructure.physics.native_noise_fit import noise_fit
from spectramr.infrastructure.physics.pe_support import (
    VALID_SUPPORT_POLICIES,
    fit_support,
    pe_band_fraction,
)

__all__ = [
    "DEFAULT_CALIBRATION",
    "VALID_SUPPORT_POLICIES",
    "ScanCoilCalibration",
    "as_slice_batch",
    "calibrate_scan",
    "fit_scan_covariance",
    "pe_band_fraction",
]

#: The ESPIRiT settings every per-scan consumer uses unless it declares its own.
#: One dict, so the precomputed-map store validates files against the values
#: the loader would have estimated with.
DEFAULT_CALIBRATION: dict[str, float | int] = {
    "acs_size": 24,
    "kernel_size": 6,
    "eigen_threshold": 0.95,
}


@dataclass(frozen=True)
class ScanCoilCalibration:
    """What one scan says about its own receive chain.

    Attributes:
        maps: ``(S, C, H, W)`` complex ESPIRiT soft-SENSE maps, one per slice.
        sampled_fraction: fraction of phase-encode columns that were acquired.
        leading_eigenvalue: ``(S, H, W)`` real ESPIRiT :math:`\\lambda_1` the
            maps were thresholded on, when asked for (``keep_eigenvalue``); else ``None``.
    """

    maps: torch.Tensor
    sampled_fraction: float
    leading_eigenvalue: torch.Tensor | None = None


def as_slice_batch(kspace: torch.Tensor) -> torch.Tensor:
    """``(C, H, W)`` or ``(S, C, H, W)`` complex -> ``(S, C, H, W)``.

    Anything else raises: a 5-D tensor or a combined ``(S, H, W)`` volume has no
    coil axis in the place ESPIRiT reads it from, and guessing one is how the
    72-coil calibration of #2322 happened.
    """
    if not torch.is_complex(kspace):
        raise TypeError(f"expected complex k-space, got {kspace.dtype}.")
    if kspace.dim() == 3:
        return kspace.unsqueeze(0)
    if kspace.dim() == 4:
        return kspace
    raise ValueError(f"expected (C, H, W) or (S, C, H, W) coil k-space, got {tuple(kspace.shape)}.")


def calibrate_scan(
    kspace: torch.Tensor,
    support: torch.Tensor,
    *,
    keep_eigenvalue: bool = False,
    support_policy: str = "band",
    acs_size: int = int(DEFAULT_CALIBRATION["acs_size"]),
    kernel_size: int = int(DEFAULT_CALIBRATION["kernel_size"]),
    eigen_threshold: float = float(DEFAULT_CALIBRATION["eigen_threshold"]),
) -> ScanCoilCalibration:
    """ESPIRiT maps for every slice of one scan.

    Args:
        kspace: raw coil k-space, ``(C, H, W)`` or ``(S, C, H, W)``, with the
            phase-encode axis last.
        support: 1-D bool over phase-encode columns.
        keep_eigenvalue: also return the per-pixel leading eigenvalue; off by
            default because it needs the eigenbasis the bare maps call discards.
        support_policy: ``band`` (default) refuses a non-band support; ``acs``
            accepts one with a central run at least ``acs_size`` wide.
        acs_size, kernel_size, eigen_threshold: ESPIRiT calibration, as in
            :func:`estimate_csm_espirit`.

    Raises:
        NonBandSupportError: the support is not a band under ``band``, or has no
            central run at least ``acs_size`` wide under ``acs``.
    """
    slices = as_slice_batch(kspace)
    if support.numel() != slices.shape[-1]:
        raise ValueError(
            f"support covers {support.numel()} phase-encode columns, k-space has "
            f"{slices.shape[-1]}."
        )
    fit_support(support, support_policy, min_width=acs_size)  # validates; raises on a refused support
    result = estimate_csm_espirit(
        slices,
        num_coils=slices.shape[1],
        kernel_size=kernel_size,
        acs_size=acs_size,
        eigen_threshold=eigen_threshold,
        return_subspace=keep_eigenvalue,
    )
    return ScanCoilCalibration(
        maps=result.maps if keep_eigenvalue else result,
        sampled_fraction=float(support.float().mean()),
        leading_eigenvalue=result.leading_eigenvalue if keep_eigenvalue else None,
    )


def fit_scan_covariance(
    kspace: torch.Tensor, support: torch.Tensor, *, support_policy: str = "band"
) -> torch.Tensor:
    """:math:`\\Sigma_n` of one repetition, ``(C, C)`` on ``kspace``'s device and dtype."""
    return noise_fit.fit_scan_covariance(kspace, support, support_policy=support_policy)
