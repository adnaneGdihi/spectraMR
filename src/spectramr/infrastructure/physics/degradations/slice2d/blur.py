"""2-D blur kernel on spectramr_io: resolution + noise (D28). D12 and D13 live in ``native_kernels``."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)


@native_axis("resolution_snr", domain=NativeDomain.COMPLEX)
def degrade_resolution_snr(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    fwhm_max_px: float = 2.5,
    snr_floor_db: float = 20.0,
) -> torch.Tensor:
    r"""D28: coupled effective-resolution loss and noise on one ``theta``, no resampling.

    k-space is multiplied by a Gaussian window whose PSF has ``FWHM = theta * fwhm_max_px`` px, then
    complex Gaussian noise calibrated to the clean k-space RMS is added, linear in ``theta`` up to
    ``snr_floor_db`` at ``theta = 1``. At ``theta = 0`` the input is returned as complex, unchanged.
    """
    return call_native(
        "resolution_snr", x, theta, seed, fwhm_max_px=fwhm_max_px, snr_floor_db=snr_floor_db
    )


# ──────────────────────────────────────────────────────────────────────
# D27 (slice_profile) — REMOVED. It was a duplicate of D12 (t2star_blur).
#
# Issue #245. ``degrade_slice_profile`` was an isotropic depthwise Gaussian blur
# with ``max_sigma_px = 3.5``; ``degrade_t2star_blur`` (D12) is an isotropic
# depthwise Gaussian blur with ``max_sigma_px = 4.0``. Same operator, same
# family, differing only in a scalar: the cosine similarity of their residuals at
# theta = 1 was **0.998**. They were counted as two independent "orthogonal"
# physics axes, which double-counted the low-pass family in every per-family
# aggregation, inflated D in the Borda sum, and inflated the family count in the
# CDRS variance penalty.
#
# Its docstring claimed to be a *through-plane* effect ("the slice-select axis
# getting a non-rectangular profile"). A through-plane effect cannot be expressed
# on the single 2-D magnitude slices this sweep runs on — there is no z-neighbour
# to partial-volume with (pitfall #19: the hypothesis is untestable on this
# data). The honest move is to delete the axis, not to dress the same blur up
# twice. The anisotropic through-plane *proxy* survives as D13 (``slice_pve``);
# the isotropic in-plane PSF survives as D12 (``t2star_blur``).
#
# ``apply_degradation("slice_profile", ...)`` now raises with the list of valid
# names (pitfall #9: no silent fallback). Consumers must drop the axis — see the
# migration note in docs/degradation_simulator_correctness.rst.
# ──────────────────────────────────────────────────────────────────────
