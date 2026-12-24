"""Coil Sensitivity Map (CSM) Utilities
====================================

Utilities for estimating, loading, and working with coil sensitivity maps
in multi-coil MRI reconstruction.

.. note:: ESPIRiT implementation matches the canonical mikgroup/espirit-python
   reference.  Calibration kernels are **flipped + conjugated → FFT** (not IFFT)
   per Uecker et al. MRM 2014.

This module provides:
- ESPIRiT-based CSM estimation
- CSM loading from various formats
- CSM validation and preprocessing
- Basic coil combination methods

.. math::

    S_{rss} = \\sqrt{\\sum_c |x_c|^2}

    S_{sense} = \frac{\\sum_c S_c^* x_c}{\\sum_c |S_c|^2}
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F

from spectramr.core.tensor_memo import TensorMemo
from spectramr.infrastructure.physics import coil_native
from spectramr.infrastructure.physics.native_csm import (
    ESPIRiTSubspace,
    calibrated_maps,
    check_device_status,
    espirit_maps,
    espirit_maps_into,
    power_iter_maps,
    read_maps,
)
from spectramr.infrastructure.physics.native_linalg import hermitian_eigh

logger = logging.getLogger(__name__)

def estimate_csm_rss(
    kspace: torch.Tensor,
    num_coils: int,
    kernel_size: int = 7,
    threshold: float = 0.05,
) -> torch.Tensor:
    """Estimate coil sensitivity maps using Root-Sum-Squares (RSS) normalization.

    NOTE: This is NOT the ESPIRiT method. It uses simple RSS normalization
    which is not robust to signal voids or aliasing. Use for testing or
    simple baselines only.

    Args:
        kspace: Complex k-space data (B, num_coils, H, W)
        num_coils: Number of coils (should match kspace.shape[1])
        kernel_size: Size of the calibration kernel (used for center crop)
        threshold: Unused in RSS method (kept for API compatibility)

    Returns:
        Complex sensitivity maps (B, num_coils, H, W)

    """
    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D")

    batch_size, n_coils, height, width = kspace.shape

    if n_coils != num_coils:
        raise ValueError(f"kspace has {n_coils} coils but num_coils={num_coils}")

    # For simplicity, implement a basic ESPIRiT-like estimation
    # In practice, this would use more sophisticated calibration

    # Convert to image domain for estimation
    from .fft_ops import ifft2c

    images = ifft2c(kspace)  # (B, num_coils, H, W)

    # Use center region for calibration (assuming fully sampled center)
    cal_size = min(kernel_size * 4, min(height, width) // 2)
    center_h = height // 2
    center_w = width // 2

    cal_images = images[
        :,
        :,
        center_h - cal_size // 2 : center_h + cal_size // 2,
        center_w - cal_size // 2 : center_w + cal_size // 2,
    ]

    # Estimate sensitivities as normalized coil images
    # This is a simplified version - real ESPIRiT uses eigenvalue decomposition
    rss = torch.sqrt(torch.sum(torch.abs(cal_images) ** 2, dim=1, keepdim=True))
    smaps = cal_images / (rss + 1e-8)

    # Interpolate back to full size (handle complex tensors)
    smaps_real = F.interpolate(
        smaps.real,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    smaps_imag = F.interpolate(
        smaps.imag,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    smaps_full = torch.complex(smaps_real, smaps_imag)

    return smaps_full


def estimate_csm_power_iter(
    kspace: torch.Tensor,
    num_coils: int,
    kernel_size: int = 7,
    num_iter: int = 10,
    seed: int = 0,
) -> torch.Tensor:
    """Power-iteration coil maps ``(B, C, H, W)`` (or 5-D, depth folded), run by spectramr_io.

    Args:
        kspace: Complex k-space; the device picks the backend (CPU, or CUDA complex64).
            A tensor that requires grad raises.
        num_coils: Number of coils
        kernel_size: Size of calibration kernel (default: 7)
        num_iter: Number of power iterations (default: 10)
    """
    return power_iter_maps(kspace, num_coils, kernel_size, num_iter, seed)


def load_csm_from_file(
    file_path: str,
    expected_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Load complex coil maps from ``.pt``/``.pth``/``.npy``/``.nii``/``.nii.gz`` (spectramr_io's readers)."""
    smaps = torch.from_numpy(read_maps(file_path))
    if expected_shape is not None and tuple(smaps.shape) != tuple(expected_shape):
        raise ValueError(
            f"Loaded CSM shape {tuple(smaps.shape)} != expected {tuple(expected_shape)} "
            f"(file_path={file_path!r})"
        )
    return smaps


def create_synthetic_csm(
    shape: tuple[int, int, int, int],
    num_coils: int = 8,
    coil_pattern: str = "birdcage",
) -> torch.Tensor:
    """Create synthetic coil sensitivity maps for testing.

    Args:
        shape: Desired shape (B, 1, H, W) - will be expanded to (B, num_coils, H, W)
        num_coils: Number of coils
        coil_pattern: Type of coil pattern ('birdcage', 'random', 'uniform')

    Returns:
        Complex sensitivity maps (B, num_coils, H, W)

    """
    batch_size, _, height, width = shape

    if coil_pattern == "birdcage":
        # Simple birdcage pattern approximation
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height),
            torch.linspace(-1, 1, width),
            indexing="ij",
        )

        smaps = []
        for coil_idx in range(num_coils):
            angle = 2 * torch.pi * coil_idx / num_coils
            phase = torch.exp(1j * angle * torch.atan2(y, x))
            sensitivity = torch.exp(-0.5 * (x**2 + y**2)) * phase
            smaps.append(sensitivity)

        smaps = torch.stack(smaps, dim=0)  # (num_coils, H, W)

    elif coil_pattern == "random":
        # Random complex sensitivities
        smaps = torch.complex(
            torch.randn(num_coils, height, width),
            torch.randn(num_coils, height, width),
        )

    elif coil_pattern == "uniform":
        # Uniform sensitivities (all coils have same sensitivity)
        smaps = torch.ones(num_coils, height, width, dtype=torch.complex64)

    else:
        raise ValueError(f"Unknown coil pattern: {coil_pattern}")

    # Normalize each coil
    smaps = smaps / (torch.abs(smaps) + 1e-8)

    # Expand to batch dimension
    smaps = smaps.unsqueeze(0).expand(batch_size, -1, -1, -1)

    return smaps


def validate_csm(
    smaps: torch.Tensor,
    kspace_shape: tuple[int, ...] | None = None,
) -> bool:
    """Validate coil sensitivity maps.

    Args:
        smaps: Sensitivity maps tensor
        kspace_shape: Expected k-space shape for compatibility check

    Returns:
        True if valid

    """
    if not torch.is_complex(smaps):
        logger.warning("CSM should be complex-valued")
        return False

    if smaps.dim() != 4:
        logger.warning(f"CSM should be 4D (B, num_coils, H, W), got {smaps.dim()}D")
        return False

    batch_size, num_coils, height, width = smaps.shape

    # Check for NaN/inf
    if torch.isnan(smaps).any() or torch.isinf(smaps).any():
        logger.warning("CSM contains NaN or inf values")
        return False

    # Check k-space compatibility
    if kspace_shape is not None:
        expected_shape = (batch_size, num_coils, height, width)
        if kspace_shape != expected_shape:
            logger.warning(f"CSM shape {expected_shape} incompatible with k-space {kspace_shape}")
            return False

    return True


def coil_combine_sense(
    coil_images: torch.Tensor,
    smaps: torch.Tensor,
    min_support_frac: float = 1e-2,
    *,
    denominator: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""SENSE (Roemer-optimal) coil combination.

    Implements the matched-filter / Roemer optimal combine

    .. math::

        \hat{x} = \frac{\sum_c S_c^* \, x_c}{\sum_c |S_c|^2}

    The :math:`\sum_c |S_c|^2` denominator is what makes this an unbiased
    estimate of the underlying magnetization: with coil images
    :math:`x_c = S_c x` it recovers :math:`x` exactly, independent of the
    overall sensitivity scale. Omitting it (as a bare matched filter does)
    leaves an intensity shading by :math:`\sum_c |S_c|^2` — harmless only
    for unit-RSS-normalized maps, wrong for general ones.

    Outside the object support :math:`\sum_c |S_c|^2 \to 0`, and the division there is
    noise over nothing. The floor is therefore **relative to the map scale** and applied
    as a **clamp**, not as an additive Tikhonov term:

    * *Relative*, because an absolute floor is meaningless against a quantity whose
      scale is set by however the maps were normalised — the same defect class as the
      D2 rician sigma (#576). The previous ``eps = 1e-8`` was 1e-8 of the map maximum,
      i.e. no protection at all: measured on 4-coil M4Raw ESPIRiT maps, 24.6% of voxels
      have :math:`\sum_c|S_c|^2 < 10^{-3}`, the worst sit at ~1e-5, and the combined
      image reached **742x its own p99** — set by 26 air voxels whose RSS was *below*
      the image median, so ``max`` was pure amplified noise.
    * *A clamp rather than ``+ lambda``*, because the additive form destroys the exact
      recovery this function's whole docstring is about. Measured on
      :math:`x_c = S_c x`: additive gives 1.7e-2 relative error, the clamp gives
      6.7e-8 — identical to no floor at all. Well-conditioned voxels are untouched by
      construction; only the ill-conditioned ones move.

    ``min_support_frac = 1e-2`` caps the SENSE noise amplification at
    :math:`1/\sqrt{0.01} = 10\times` the best-conditioned voxel. Measured effect on the
    same M4Raw slice, against the RSS combination's physically bounded peak of 51.4:

    .. code-block:: text

        min_support_frac   |SENSE| max   in-object bias   voxels clamped
        0 (was: +1e-8)         1.6e+06           0.000%             0.0%
        1e-3                     276.5           0.000%            24.6%
        1e-2                      88.5           0.000%            25.5%
        3e-2                      52.9           0.000%            26.5%

    The ~25% that clamp at every setting are the air: the floor bites exactly where the
    maps have no support, which is what it is for.

    Args:
        coil_images: Complex coil images (B, num_coils, H, W)
        smaps: Complex sensitivity maps (B, num_coils, H, W)
        min_support_frac: Lower bound on :math:`\sum_c |S_c|^2`, as a fraction of that
            map's own spatial maximum. ``0.0`` restores the unprotected division.
        denominator: :func:`sense_denominator` of the same ``smaps`` and
            ``min_support_frac``, for a caller combining several images with one map set.

    Returns:
        Combined image (B, 1, H, W)

    """
    if (
        denominator is None
        and coil_images.shape == smaps.shape
        and coil_images.is_complex()
        and smaps.dtype == coil_images.dtype
        and coil_native.on_host(coil_images, smaps)
    ):
        return coil_native.sense_combine(coil_images, smaps, 1, min_support_frac)
    numerator = torch.sum(coil_images * smaps.conj(), dim=1, keepdim=True)
    if denominator is None:
        denominator = sense_denominator(smaps, min_support_frac)
    return numerator / denominator


def sense_denominator(smaps: torch.Tensor, min_support_frac: float = 1e-2) -> torch.Tensor:
    r"""The floored :math:`\sum_c |S_c|^2` that :func:`coil_combine_sense` divides by."""
    denominator, floor = _support_floor(smaps, min_support_frac)
    return denominator.clamp(min=floor)


def _support_floor(smaps: torch.Tensor, min_support_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
    r"""``(\sum_c |S_c|^2, floor)``, the floor relative to each image's own peak."""
    denominator = torch.sum((smaps.conj() * smaps).real, dim=1, keepdim=True)
    # Per-image maximum: a batch may mix anatomies, and one subject's map scale must not
    # set another's floor.
    peak = denominator.amax(dim=(-2, -1), keepdim=True)
    floor = (float(min_support_frac) * peak).clamp(min=torch.finfo(peak.dtype).tiny)
    return denominator, floor


def coil_support(smaps: torch.Tensor, min_support_frac: float = 1e-2) -> torch.Tensor:
    r"""Boolean ``(B, 1, H, W)``: the pixels the maps cover, at the SENSE combine's floor.

    Where :math:`\sum_c |S_c|^2` is below the floor no coil measures the pixel, so
    an image predicted there is unidentifiable from :math:`A = MFS` and must be
    zeroed rather than scored or transformed.
    """
    denominator, floor = _support_floor(smaps, min_support_frac)
    return denominator >= floor


def estimate_acs_hanning_csm(
    kspace: torch.Tensor,
    center_fraction: float = 0.03,
) -> torch.Tensor:
    """Estimate coil sensitivity maps using center ACS region with 2D Hanning window.

    This captures the low-frequency phase and magnitude profile of each coil,
    useful for SENSE-based validation and cross-contrast applications.

    Args:
        kspace: Complex k-space data (B, num_coils, H, W).
                Must be centered (low frequencies in the middle).
        center_fraction: Fraction of k-space center to extract (default 0.03 -> 3%).

    Returns:
        Complex sensitivity maps (B, num_coils, H, W).
    """
    from .fft_ops import ifft2c

    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D")

    B, C, H, W = kspace.shape

    # 1. Define ACS region size
    acs_h = max(1, int(H * center_fraction))
    acs_w = max(1, int(W * center_fraction))

    # 2. Extract ACS region (center crop)
    center_h, center_w = H // 2, W // 2
    h_start = center_h - acs_h // 2
    h_end = h_start + acs_h
    w_start = center_w - acs_w // 2
    w_end = w_start + acs_w

    kspace_acs = torch.zeros_like(kspace)
    kspace_acs[:, :, h_start:h_end, w_start:w_end] = kspace[:, :, h_start:h_end, w_start:w_end]

    # 3. Apply 2D Hanning window to avoid ringing artifacts
    # Create 1D Hanning windows and use outer product for 2D
    window_h = torch.hann_window(acs_h, device=kspace.device, dtype=kspace.real.dtype)
    window_w = torch.hann_window(acs_w, device=kspace.device, dtype=kspace.real.dtype)
    hanning_2d = torch.outer(window_h, window_w)  # (acs_h, acs_w)

    # Broadcast to (B, C, acs_h, acs_w) and apply the window
    kspace_acs[:, :, h_start:h_end, w_start:w_end] *= hanning_2d.unsqueeze(0).unsqueeze(0)

    # 4. Transform to image domain to retrieve low-res coil images
    low_res_coil_images = ifft2c(kspace_acs)  # (B, C, H, W) complex

    # 5. Calculate Root-Sum-Square (RSS) magnitude across coils to represent Anatomy
    rss_mag = torch.sqrt(torch.sum(torch.abs(low_res_coil_images) ** 2, dim=1, keepdim=True))

    # 6. Normalize per-coil images by the RSS magnitude to isolate Coil Phase/Bias (S_c)
    # Adding small epsilon to prevent division by zero in the background air region
    smaps = low_res_coil_images / (rss_mag + 1e-8)

    return smaps


def espirit_acs_window(
    height: int, width: int, acs_size: int | tuple[int, int]
) -> tuple[slice, slice]:
    """The centred ``(rows, cols)`` window :func:`estimate_csm_espirit` calibrates from.

    The maps depend on k-space only through this window (and the matrix size), so a
    caller can key a cache on its content.
    """
    if isinstance(acs_size, int):
        acs_h, acs_w = min(acs_size, height), min(acs_size, width)
    else:
        acs_h, acs_w = min(acs_size[0], height), min(acs_size[1], width)
    h0 = height // 2 - acs_h // 2
    w0 = width // 2 - acs_w // 2
    return slice(h0, h0 + acs_h), slice(w0, w0 + acs_w)


def espirit_min_acs_size(
    num_coils: int,
    kernel_size: int = 6,
    *,
    patch_margin: float = 1.5,
    max_acs: int | None = None,
) -> int:
    """Smallest square ACS side that keeps ESPIRiT calibration full-rank.

    The block-Hankel calibration matrix has ``(acs - kernel + 1)**2`` patch rows
    against ``kernel**2 * num_coils`` unknowns; :func:`estimate_csm_espirit`
    raises when the rows are fewer than the unknowns. This returns the smallest
    square ACS side with at least ``patch_margin`` rows per unknown (``1.5`` ->
    well-conditioned, not merely square). Callers holding a *fully sampled*
    calibration region (e.g. a NEX-merged pseudo-GT) may enlarge the ACS to this
    value to avoid a rank-deficient fall-back on many-coil data (#309).

    Only valid for fully sampled data — never use it to grow the ACS past an
    undersampling mask, which would pull zero-filled lines into the calibration.

    Args:
        num_coils: Coil count ``C`` in the k-space to calibrate.
        kernel_size: ESPIRiT calibration kernel side (must match the estimate call).
        patch_margin: Required patch-rows-per-unknown ratio (>= 1.0).
        max_acs: Optional upper clamp (the fully-sampled extent ``min(H, W)``);
            when the clamp is below the viable side the estimate may still raise,
            which is correct — the geometry is genuinely infeasible.
    """
    if num_coils < 1:
        raise ValueError(f"num_coils must be >= 1, got {num_coils}")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    if patch_margin < 1.0:
        raise ValueError(f"patch_margin must be >= 1.0, got {patch_margin}")
    unknowns = kernel_size * kernel_size * num_coils
    needed_patches = patch_margin * unknowns
    side = kernel_size - 1 + math.ceil(math.sqrt(needed_patches))
    if max_acs is not None:
        side = min(side, max_acs)
    return side


def _native_espirit_serves(kspace: torch.Tensor) -> bool:
    """spectramr_io's ESPIRiT takes complex64 k-space with no autograd graph (a device it lacks
    raises there); autograd and complex128 stay torch."""
    return kspace.dtype == torch.complex64 and not (
        torch.is_grad_enabled() and kspace.requires_grad
    )


def estimate_csm_espirit(
    kspace: torch.Tensor,
    num_coils: int,
    kernel_size: int = 6,
    acs_size: int | tuple[int, int] = 24,
    sigma_threshold: float = 0.02,
    eigen_threshold: float = 0.95,
    phase_ref_coil: int = 0,
    max_n_keep: int | None = None,
    *,
    return_subspace: bool = False,
) -> torch.Tensor | ESPIRiTSubspace:
    """Estimate coil sensitivity maps using the canonical ESPIRiT algorithm.

    Implements the full 7-step ESPIRiT pipeline from Uecker et al.,
    *ESPIRiT — an eigenvalue approach to autocalibrating parallel MRI:
    Where SENSE meets GRAPPA*, MRM 2014.

    Steps:
        1. Extract the Auto-Calibration Signal (ACS) region from k-space center.
        2. Build calibration matrix **A** from overlapping k-space patches.
        3. SVD of A; retain right singular vectors above ``sigma_threshold``.
        4. IFFT retained vectors to image domain → per-pixel matrix G.
        5. Per-pixel Gram matrix: M_q = G_q^H G_q.
        6. Eigen-decompose M_q; keep eigenvector for λ ≈ 1 (in-support mask).
        7. Phase-reference to ``phase_ref_coil`` and RSS-normalize.

    Args:
        kspace: Complex k-space data ``(B, C, H, W)`` — DC must be at center
            (i.e. after ``torch.fft.fftshift``).
        num_coils: Expected number of coils; must equal ``kspace.shape[1]``.
        kernel_size: Width/height of the sliding calibration patch (default: 6).
        acs_size: Number of ACS lines extracted from the k-space center.
            An ``int`` extracts a square region; a ``(H, W)`` tuple extracts a
            rectangular region.  For ultra-low-field data (e.g. M4Raw at 0.3T)
            use the **full readout dimension** to maximize the number of
            calibration patches: ``acs_size=(256, 30)`` (default: 24).
        sigma_threshold: Fraction of the largest singular value below which
            columns of V are considered noise and discarded (default: 0.02).
        eigen_threshold: Pixels whose leading eigenvalue is below this threshold
            are considered outside-of-support and are zeroed out (default: 0.95).
        phase_ref_coil: Index of the coil used as phase reference (default: 0).
        max_n_keep: Hard upper bound on the number of retained singular vectors.
            ``None`` means no limit (only ``sigma_threshold`` decides).

    Returns:
        Complex sensitivity maps ``(B, C, H, W)``.

    Raises:
        ValueError: If ``kspace`` is not 4-D or coil count mismatches.
    """
    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D.")

    batch_size, n_coils, height, width = kspace.shape
    if n_coils != num_coils:
        raise ValueError(f"kspace has {n_coils} coils but num_coils={num_coils}.")

    device = kspace.device
    dtype = kspace.dtype  # complex64 or complex128

    # -----------------------------------------------------------------------
    # Step 1: Extract ACS region
    # -----------------------------------------------------------------------
    acs_rows, acs_cols = espirit_acs_window(height, width, acs_size)
    acs_h, acs_w = acs_rows.stop - acs_rows.start, acs_cols.stop - acs_cols.start

    if acs_h < kernel_size or acs_w < kernel_size:
        raise ValueError(
            f"ESPIRiT ACS region ({acs_h}x{acs_w}) must be >= kernel_size "
            f"({kernel_size}) in both dimensions; increase acs_size or reduce "
            f"kernel_size."
        )

    # Rank viability: the block-Hankel calibration matrix has n_patches rows
    # against kernel²·coils unknowns. When n_patches < unknowns it is
    # rank-deficient → ill-conditioned / non-finite maps (the exp_11 kernel12/
    # acs24/4-coil divergence). Raise rather than emit a silent bad map (#9/#16).
    n_patches = (acs_h - kernel_size + 1) * (acs_w - kernel_size + 1)
    unknowns = kernel_size * kernel_size * n_coils
    if n_patches < unknowns:
        # Name the value that WOULD work. "increase acs_size" alone leaves the
        # caller solving (acs - k + 1)^2 >= margin*k^2*C by hand, and the whole
        # point of espirit_min_acs_size is that the repo already knows the answer.
        viable = espirit_min_acs_size(n_coils, kernel_size=kernel_size, max_acs=min(height, width))
        raise ValueError(
            f"ESPIRiT calibration is rank-deficient: {n_patches} ACS patches "
            f"({acs_h}x{acs_w}, kernel {kernel_size}) < {unknowns} unknowns "
            f"(kernel²·coils = {kernel_size}²·{n_coils}). Reduce kernel_size or "
            f"raise acs_size to at least {viable} (espirit_min_acs_size for "
            f"{n_coils} coils at kernel {kernel_size}). Only widen the ACS over a "
            f"FULLY SAMPLED region -- growing it past an undersampling mask pulls "
            f"zero-filled lines into the calibration."
        )

    native = _native_espirit_serves(kspace)
    if native and kspace.device.type != "cpu":
        made = espirit_maps(
            kspace.detach(),
            kernel_size=kernel_size,
            acs_size=(acs_h, acs_w),
            sigma_threshold=sigma_threshold,
            eigen_threshold=eigen_threshold,
            phase_ref_coil=phase_ref_coil,
            max_n_keep=max_n_keep,
            return_subspace=return_subspace,
        )
        # The kernel's data checks are deferred; read them here so bad data raises as on CPU.
        check_device_status(kspace.device)
        return made

    def _native_maps() -> torch.Tensor:
        maps = torch.empty(kspace.shape, dtype=kspace.dtype)
        espirit_maps_into(
            kspace.detach().resolve_conj().resolve_neg().contiguous().numpy(), maps.numpy(),
            (acs_rows.start, acs_rows.stop), (acs_cols.start, acs_cols.stop),
            kernel_size, sigma_threshold, eigen_threshold, phase_ref_coil, max_n_keep,
        )  # fmt: skip
        if not bool(torch.isfinite(maps).all()):
            raise ValueError(
                f"ESPIRiT produced non-finite maps (acs {acs_h}x{acs_w}, kernel {kernel_size}, "
                f"{n_coils} coils); calibration is singular/ill-conditioned."
            )
        return maps

    if native and not return_subspace:
        return _native_maps()

    # acs: (B, C, acs_h, acs_w)
    acs = kspace[:, :, acs_rows, acs_cols]

    # We operate per-batch item. Collect smaps for each item then stack.
    smaps_batch: list[torch.Tensor] = []
    null_batch: list[torch.Tensor] = []
    lead_batch: list[torch.Tensor] = []
    second_batch: list[torch.Tensor] = []

    for b in range(batch_size):
        acs_b = acs[b]  # (C, acs_h, acs_w)

        # -------------------------------------------------------------------
        # Step 2: Build calibration matrix A  (Hankel / block-Hankel)
        #
        # Each row = one overlapping k×k patch across ALL coils, flattened
        # in **spatial-major** order: (k, k, C).  This matches the
        # BART / SigPy convention and is critical: the right singular
        # vectors V will be reshaped as (k, k, C), so every contiguous
        # block of nc elements describes the same k-space location across
        # all coils.
        #
        # Shape: (n_patches, kernel_size * kernel_size * C)
        # -------------------------------------------------------------------
        # unfold -> (C, n_rows, n_cols, k, k); rows enumerate patches row-major.
        A = (
            acs_b.unfold(1, kernel_size, 1)
            .unfold(2, kernel_size, 1)
            .permute(1, 2, 3, 4, 0)
            .reshape(-1, kernel_size * kernel_size * n_coils)
        )  # (n_patches, k*k*C)

        # -------------------------------------------------------------------
        # Step 3: SVD of A; threshold singular values
        # -------------------------------------------------------------------
        # torch.linalg.svd returns U (m×k), S (k,), Vh (k×n)
        _U, S, Vh = torch.linalg.svd(A, full_matrices=False)

        s_max = S[0] if S.numel() > 0 else torch.tensor(1.0, device=device)
        sig_keep_mask = (sigma_threshold * s_max) < S
        if max_n_keep is not None:
            # Limit number of kept vectors to avoid memory explosion
            keep_indices = sig_keep_mask.nonzero(as_tuple=False).squeeze(-1)
            if keep_indices.numel() > max_n_keep:
                keep_indices = keep_indices[:max_n_keep]
            sig_keep_mask = torch.zeros_like(sig_keep_mask)
            sig_keep_mask[keep_indices] = True

        V_parallel = Vh[sig_keep_mask, :]  # (n_keep, k*k*C)
        n_keep = V_parallel.shape[0]

        if n_keep == 0:
            # Fallback: keep at least the leading singular vector
            V_parallel = Vh[:1, :]
            n_keep = 1

        # Reshape to (n_keep, k, k, C) then transpose to (n_keep, C, k, k)
        # so the rest of the pipeline works in PyTorch (C, H, W) layout.
        V_reshaped = V_parallel.reshape(n_keep, kernel_size, kernel_size, n_coils).permute(
            0, 3, 1, 2
        )

        # -------------------------------------------------------------------
        # Step 4: Flip kernel, zero-pad, then FFT2
        #
        # Reference: mikgroup/espirit-python (espirit.py)
        #   V_col = Vh.conj().T          # V columns
        #   ker = flip(V_col).conj()     # flip + conj of V column
        #
        # Since our code stores **Vh rows** (= conj of V columns):
        #   flip(conj(Vh_row)).conj()  ≡  flip(Vh_row)
        #
        # So we only need to flip — NO conjugation needed.
        # -------------------------------------------------------------------
        V_flipped = V_reshaped.flip(dims=(-2, -1))

        # Centered FFT2 (ifftshift before, fft2, fftshift after) with ortho norm.
        # Both shifts are permutations, so neither touches the full stack: the
        # kernel centred at (ch, cw) is written straight to its ifftshifted
        # (wrapped) indices, and the fftshift is applied to the per-pixel Gram M.
        rows = (torch.arange(kernel_size, device=device) - kernel_size // 2) % height
        cols = (torch.arange(kernel_size, device=device) - kernel_size // 2) % width
        kernel_wrapped = torch.zeros(n_keep, n_coils, height, width, dtype=dtype, device=device)
        kernel_wrapped[:, :, rows[:, None], cols[None, :]] = V_flipped
        g_raw = torch.fft.fft2(kernel_wrapped, dim=(-2, -1), norm="ortho")  # unshifted

        # Explicit scaling to match BART eigenvalue range [0, 1]
        # sqrt(H*W) / sqrt(k²) per basis function → (H*W)/k² in Gram matrix
        espirit_scale = math.sqrt(height * width) / math.sqrt(kernel_size**2)
        G = g_raw * espirit_scale

        # -------------------------------------------------------------------
        # Step 5: Per-pixel Gram matrix  M_q = G_q^H G_q
        #
        # The scaling factor is already embedded in G (Step 4), so the
        # eigenvalues naturally fall in [0, 1]:
        #   - In-support:     max eigenvalue → 1.0  (SENSE signal subspace)
        #   - Out-of-support: max eigenvalue → 0.0  (noise-only)
        # -------------------------------------------------------------------
        G_flat = G.reshape(n_keep, n_coils, height * width)  # (n_keep, C, N)
        # Contiguous: a strided batch of tiny complex matrices makes CPU bmm copy per pixel (~3x slower).
        g_pix = G_flat.permute(2, 1, 0).contiguous()  # (N, C, n_keep)
        M = g_pix @ g_pix.conj().transpose(-2, -1)  # (N, C, C), unshifted pixel order
        M = (
            M.reshape(height, width, n_coils, n_coils)
            .roll(shifts=(height // 2, width // 2), dims=(0, 1))
            .reshape(height * width, n_coils, n_coils)
        )

        # -------------------------------------------------------------------
        # Step 6: Per-pixel eigendecomposition and Soft-SENSE Weighting
        # Eigenvalues ascending. spectramr_io's eigh fixes each eigenvector's phase its own way;
        # everything below is phase-invariant (projectors, magnitudes, the phase_ref_coil rotation).
        # -------------------------------------------------------------------
        eigenvalues, eigenvectors = hermitian_eigh(M)  # (N, C), (N, C, C)
        # Finite-guard: a singular/ill-conditioned Gram (e.g. rank-deficient
        # calibration on low-SNR data) can yield NaN/Inf eig; never propagate
        # that into a coil map feeding a training loss (#9). Raise loudly.
        if not (torch.isfinite(eigenvalues).all() and torch.isfinite(eigenvectors).all()):
            raise ValueError(
                f"ESPIRiT eigendecomposition produced non-finite values "
                f"(acs {acs_h}x{acs_w}, kernel {kernel_size}, {n_coils} coils, "
                f"n_keep {n_keep}); calibration is singular/ill-conditioned."
            )
        # Leading eigenvector = last column (highest eigenvalue)
        lead_eigenval = eigenvalues[:, -1]  # (N,)  real
        lead_eigenvec = eigenvectors[:, :, -1]  # (N, C) complex

        if return_subspace:
            # The C - k eigenvectors BELOW the support threshold span directions
            # no coil combination can produce, so a physical signal has exactly
            # zero component there. Built from the same eigendecomposition the
            # maps come from rather than recomputed, so the two cannot disagree.
            in_support = eigenvalues >= eigen_threshold  # (N, C)
            basis = eigenvectors * in_support.unsqueeze(1).to(eigenvectors.dtype)
            signal_proj = basis @ basis.conj().transpose(-2, -1)  # (N, C, C)
            identity = torch.eye(n_coils, dtype=signal_proj.dtype, device=signal_proj.device)
            null_batch.append(
                (identity - signal_proj).reshape(height, width, n_coils, n_coils)
            )
            lead_batch.append(lead_eigenval.reshape(height, width))
            second_batch.append(eigenvalues[:, -2].reshape(height, width))

        # ESPIRiT Soft-SENSE Weighting (Replaces the hard boolean mask)
        # We linearly map the eigenvalues from the threshold up to 1.0.
        # This smoothly tapers the boundaries to exactly zero, preventing jagged cutouts.
        weights = (lead_eigenval - eigen_threshold) / (1.0 - eigen_threshold)
        weights = torch.clamp(weights, min=0.0, max=1.0)

        # Multiply the normalized eigenvectors by the soft weights
        smaps_flat = lead_eigenvec * weights.unsqueeze(-1)  # (N, C)

        # Reshape to (C, H, W)
        smaps_b = smaps_flat.permute(1, 0).reshape(n_coils, height, width)

        # -------------------------------------------------------------------
        # Step 7: Phase reference
        # Note: torch.linalg.eigh inherently provides orthonormal eigenvectors,
        # so sum(|s_c|^2) = 1. The soft weighting applied above correctly
        # handles the background mask. No further RSS division is needed.
        # -------------------------------------------------------------------
        ref_phase = torch.angle(smaps_b[phase_ref_coil : phase_ref_coil + 1, :, :])
        smaps_b = smaps_b * torch.exp(-1j * ref_phase)

        smaps_batch.append(smaps_b)

    # Stack batch dimension: (B, C, H, W)
    maps = torch.stack(smaps_batch, dim=0)
    if not return_subspace:
        return maps
    if native:  # the maps are the same with or without the subspace; only the eigen products come from torch
        maps = _native_maps()
    return ESPIRiTSubspace(
        maps=maps,
        null_projector=torch.stack(null_batch, dim=0),
        leading_eigenvalue=torch.stack(lead_batch, dim=0),
        second_eigenvalue=torch.stack(second_batch, dim=0),
    )


def estimate_csm_pinn(
    kspace: torch.Tensor,
    num_coils: int,
    epochs: int = 1500,
    lr: float = 1e-4,
    lambda_pde_max: float = 1000.0,
    lambda_norm: float = 10.0,
    acs_fraction: float = 0.08,
    **kwargs,
) -> torch.Tensor:
    r"""Estimate coil sensitivity maps via zero-shot PINN optimization.

    Performs **subject-specific, zero-shot** optimization of a SIREN coordinate
    network :math:`G_\theta` using strictly the data from *this specific scan*.
    No pre-training or external ground-truth maps are required.

    The optimisation objective has exactly three terms:

    .. math::

        \mathcal{L}_{Total}(\theta) = \mathcal{L}_{DC}
            + \lambda_{PDE}\,\mathcal{L}_{PDE}
            + \lambda_{Norm}\,\mathcal{L}_{Norm}

    **A. Data Consistency (DC) Loss** — anchors to measured ACS k-space:

    .. math::

        \mathcal{L}_{DC} = \sum_{c} \left\|
            \mathcal{M}_{ACS} \odot \mathcal{F}\bigl(
                S_c(x,y;\theta) \cdot \hat{m}(x,y)
            \bigr) - \mathbf{y}_{c,ACS}
        \right\|_2^2

    **B. PDE Physics Prior** — Helmholtz/Laplace extrapolation:

    .. math::

        \mathcal{L}_{PDE} = \frac{1}{N} \sum_i \sum_c \left\|
            \nabla^2 S_c(\mathbf{p}_i;\theta) + k^2 S_c(\mathbf{p}_i;\theta)
        \right\|_2^2

    **C. Normalization Prior** — unit-norm coil vectors (Uecker NLINV):

    .. math::

        \mathcal{L}_{Norm} = \sum_{x,y} \left(
            1 - \sum_c |S_c(x,y;\theta)|^2
        \right)^2

    References:
        - Ulyanov et al., "Deep Image Prior", CVPR 2018
        - Uecker et al., "Regularized nonlinear inversion...", MRM 2008
        - Yaman et al., "Self-Supervised Physics-Guided...", MRM 2020

    Args:
        kspace: Complex k-space ``(B, C, H, W)`` with DC at center.
        num_coils: Number of receive coils.
        epochs: Adam optimisation steps per batch item.
        lr: Learning rate for the SIREN model.
        lambda_pde_max: Maximum weight for adaptive PDE gradient scaling.
        lambda_norm: Weight for the normalization loss :math:`\lambda_{Norm}`.
        acs_fraction: Fraction of k-space center used as ACS calibration region.

    Returns:
        Complex sensitivity maps ``(B, C, H, W)``.
    """
    from spectramr.models.generators.siren_pinn import SirenSensNet, get_last_shared_layer
    from spectramr.models.losses.pde_losses import HelmholtzPDELoss

    from .fft_ops import fft2c, ifft2c

    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D.")

    batch_size, n_coils, height, width = kspace.shape
    if n_coils != num_coils:
        raise ValueError(f"kspace has {n_coils} coils but num_coils={num_coils}.")

    device = kspace.device

    # Extract kwargs mapped from YAML
    hidden_features = kwargs.get("hidden_features", 256)
    hidden_layers = kwargs.get("hidden_layers", 4)
    first_omega_0 = kwargs.get("first_omega_0", 30.0)
    hidden_omega_0 = kwargs.get("hidden_omega_0", 30.0)
    collocation_points = kwargs.get("collocation_points", 2048)
    # Note: lambda_tv can be mapped if TV is implemented

    # ──────────────────────────────────────────────────────────────────
    # 1. Build the explicit ACS binary mask  M_acs  (frozen)
    # ──────────────────────────────────────────────────────────────────
    acs_h = max(1, int(height * acs_fraction))
    acs_w = max(1, int(width * acs_fraction))
    center_h, center_w = height // 2, width // 2

    h0, h1 = center_h - acs_h // 2, center_h - acs_h // 2 + acs_h
    w0, w1 = center_w - acs_w // 2, center_w - acs_w // 2 + acs_w

    acs_mask = torch.zeros(1, 1, height, width, device=device)
    acs_mask[:, :, h0:h1, w0:w1] = 1.0  # (1, 1, H, W) — broadcasts over B, C

    # ──────────────────────────────────────────────────────────────────
    # 2. Compute magnitude proxy  m_hat  (RSS of zero-filled ACS)
    # ──────────────────────────────────────────────────────────────────
    kspace_acs = kspace * acs_mask  # (B, C, H, W) — zero outside ACS
    low_res_coil_images = ifft2c(kspace_acs)  # (B, C, H, W) complex
    # RSS across coils → (B, H, W)  real-valued magnitude proxy
    m_hat_batch = torch.sqrt(torch.sum(torch.abs(low_res_coil_images) ** 2, dim=1) + 1e-12)

    # Measured ACS k-space  y_acs  (frozen target)
    y_acs = kspace * acs_mask  # (B, C, H, W)

    # ──────────────────────────────────────────────────────────────────
    # 3. Normalised coordinate grid  [-1, 1]²
    # ──────────────────────────────────────────────────────────────────
    gy = torch.linspace(-1, 1, height, device=device)
    gx = torch.linspace(-1, 1, width, device=device)
    mgrid = torch.stack(torch.meshgrid(gy, gx, indexing="ij"), dim=-1)
    coords_base = mgrid.reshape(-1, 2)  # (H*W, 2)

    smaps_out = []

    # ──────────────────────────────────────────────────────────────────
    # 4. Per-subject zero-shot optimisation loop
    # ──────────────────────────────────────────────────────────────────
    for b in range(batch_size):
        logger.info("PINN CSM: batch %d/%d — %d epochs", b + 1, batch_size, epochs)

        m_hat = m_hat_batch[b]  # (H, W) — frozen anatomy proxy
        y_acs_b = y_acs[b]  # (C, H, W) — frozen measured ACS

        # Fresh untrained SIREN for each subject (Deep Image Prior paradigm)
        model = SirenSensNet(
            in_features=2,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=num_coils * 2,
            first_omega_0=first_omega_0,
            hidden_omega_0=hidden_omega_0,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        pde_criterion = HelmholtzPDELoss(k_sq=0.0).to(device)

        coords_dc = coords_base.clone().detach()  # detached for DC path
        coords_pde = coords_base.clone()  # base for random PDE sub-batches

        for epoch in range(epochs):
            optimizer.zero_grad()

            # ── A. Data Consistency Loss ─────────────────────────────
            # Predict S_c on full grid → reshape → apply forward model
            S_r, S_i = model(coords_dc)  # (H*W, C_coils)
            S_complex = torch.complex(S_r, S_i)  # (H*W, C_coils)
            S_2d = S_complex.T.reshape(num_coils, height, width)  # (C, H, W)

            # Forward model:  F(S_c · m_hat) masked to ACS
            weighted = S_2d * m_hat.unsqueeze(0)  # (C, H, W)
            kspace_pred = fft2c(weighted.unsqueeze(0)).squeeze(0)  # (C, H, W)
            kspace_pred_acs = kspace_pred * acs_mask.squeeze(0)  # (C, H, W)

            dc_loss = torch.mean(torch.abs(kspace_pred_acs - y_acs_b) ** 2)

            # ── B. PDE Loss (random sub-batch) ──────────────────────
            n_pde = min(collocation_points, height * width)
            idx = torch.randperm(height * width, device=device)[:n_pde]
            coords_pde_batch = coords_pde[idx].clone().detach().requires_grad_(True)

            S_r_pde, S_i_pde = model(coords_pde_batch)
            pde_loss = pde_criterion(S_r_pde, S_i_pde, coords_pde_batch)

            # ── C. Normalization Loss ───────────────────────────────
            # |S_c|² summed over coils → should equal 1 everywhere
            S_mag_sq = S_r**2 + S_i**2  # (H*W, C_coils)
            sum_mag_sq = S_mag_sq.sum(dim=-1)  # (H*W,)
            norm_loss = torch.mean((1.0 - sum_mag_sq) ** 2)

            # ── Adaptive PDE weighting (GradNorm-style) ─────────────
            shared_w = get_last_shared_layer(model)
            grad_dc = torch.autograd.grad(dc_loss, shared_w, retain_graph=True)[0]
            grad_pde = torch.autograd.grad(pde_loss, shared_w, retain_graph=True)[0]

            lam_pde = (
                torch.max(torch.abs(grad_dc)) / (torch.mean(torch.abs(grad_pde)) + 1e-8)
            ).item()
            lam_pde = min(lam_pde, lambda_pde_max)

            # ── Total loss ──────────────────────────────────────────
            total_loss = dc_loss + lam_pde * pde_loss + lambda_norm * norm_loss
            total_loss.backward()
            optimizer.step()

            if epoch % 200 == 0 or epoch == epochs - 1:
                logger.info(
                    "  [%4d/%d] DC=%.4e  PDE=%.4e (λ=%.1f)  Norm=%.4e  Total=%.4e",
                    epoch,
                    epochs,
                    dc_loss.item(),
                    pde_loss.item(),
                    lam_pde,
                    norm_loss.item(),
                    total_loss.item(),
                )

        # ── Extract final map ───────────────────────────────────────
        with torch.no_grad():
            S_r_final, S_i_final = model(coords_dc)
            S_pinn = torch.complex(S_r_final, S_i_final)
            S_pinn = S_pinn.T.reshape(num_coils, height, width)
            smaps_out.append(S_pinn)

    return torch.stack(smaps_out, dim=0)


def extract_acs_region(kspace: torch.Tensor, acs_size: int | tuple[int, int]) -> torch.Tensor:
    """Crop the central ACS block from DC-centered k-space ``(B, C, H, W)``.

    Coil maps are acceleration-invariant → calibrate only from the dense,
    fully-sampled low-frequency center, never the aliased periphery.
    """
    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D.")
    _, _, height, width = kspace.shape
    if isinstance(acs_size, int):
        acs_h, acs_w = min(acs_size, height), min(acs_size, width)
    else:
        acs_h, acs_w = min(acs_size[0], height), min(acs_size[1], width)
    h0, w0 = height // 2 - acs_h // 2, width // 2 - acs_w // 2
    return kspace[:, :, h0 : h0 + acs_h, w0 : w0 + acs_w]


def estimate_smaps(
    kspace: torch.Tensor,
    method: str = "power_iter",
    *,
    kernel_size: int = 6,
    acs_size: int = 24,
    eigen_threshold: float = 0.95,
    maps_path: str | None = None,
    acs_only: bool = False,
    **_ignored,
) -> torch.Tensor | None:
    """Config-driven sensitivity-map dispatcher.

    Routes to the appropriate ``estimate_csm_*`` primitive based on ``method``.
    Raises on an unknown method (no silent fallback — CLAUDE.md pitfall #9/#15).

    Args:
        kspace: Complex k-space ``(B, C, H, W)``.
        method: One of ``none``, ``power_iter``, ``espirit``, ``pinn``, ``rss``,
            ``file``.
        kernel_size: Calibration kernel size (power_iter / espirit).
        acs_size: Autocalibration-region size (espirit).
        eigen_threshold: ESPIRiT eigenvalue threshold.
        maps_path: Required when ``method == "file"``.
        acs_only: Pre-crop to the central ``acs_size`` block before dispatch so
            out-of-ACS aliasing cannot leak into the calibration (fixes
            ``power_iter``, which otherwise IFFTs the whole tensor).

    Returns:
        Complex sensitivity maps ``(B, C, H, W)``, or ``None`` for ``method="none"``.
    """
    n_coils = kspace.shape[1]
    if method == "none":
        return None
    if acs_only and method in ("power_iter", "espirit"):
        kspace = extract_acs_region(kspace, acs_size)
        if method == "power_iter" and min(kspace.shape[-2:]) < kernel_size:
            raise ValueError(
                f"ACS region {tuple(kspace.shape[-2:])} smaller than "
                f"kernel_size={kernel_size}; increase acs_size or reduce kernel_size."
            )
    if method == "power_iter":
        return estimate_csm_power_iter(kspace, n_coils, kernel_size=kernel_size)
    if method == "espirit":
        return estimate_csm_espirit(
            kspace,
            n_coils,
            kernel_size=kernel_size,
            acs_size=acs_size,
            eigen_threshold=eigen_threshold,
        )
    if method == "rss":
        return estimate_csm_rss(kspace, n_coils)
    if method == "pinn":
        return estimate_csm_pinn(kspace, n_coils)
    if method == "file":
        if not maps_path:
            raise ValueError("estimation method='file' requires maps_path")
        return load_csm_from_file(maps_path)
    raise ValueError(
        f"Unknown sensitivity estimation method {method!r}. Valid: "
        "none, power_iter, espirit, pinn, rss, file."
    )


def estimate_smaps_calibrated(
    kspace: torch.Tensor,
    *,
    log_scaled: bool,
    method: str = "power_iter",
    out_size: tuple[int, int] | None = None,
    eps: float = 1e-8,
    **estimation_kwargs: object,
) -> torch.Tensor | None:
    """Calibrate coil maps from the ACS and return them RSS-normalised at full size.

    The one owner (non-negotiable 17) of the sequence every runtime consumer needs, reached through
    :func:`estimate_smaps_from_measurement` by training, validation and sampling alike: confine the
    calibration to the ACS, estimate (``spectramr_io`` for ``power_iter`` and ``espirit``, which
    returns at input resolution), and normalise so ``sum_c |s_c|^2 == 1``.

    **The normalisation runs last.** Interpolating ``real`` and ``imag`` of an already normalised map
    returns the chord between two unit-modulus phases and collapses the modulus between grid nodes
    (#2213), so ``out_size``, needed only when the k-space differs from the image grid, resizes first.

    **Calibration runs on linear k-space.** Each coil's k-space is the object's
    spectrum convolved with that coil's sensitivity spectrum, and that is the
    relation the estimators invert. ``log1p`` compression breaks it, so a
    compressed input is decompressed first. On a four-coil phantom, maps
    calibrated from compressed k-space were 15.1 degrees off the true coil
    vectors inside the object, against 1.7 from linear k-space (#2488). The
    percentile scale needs no undoing: the maps are RSS-normalised.

    Args:
        kspace: Complex k-space ``(B, C, H, W)``, DC centred.
        log_scaled: Whether ``kspace`` is ``log1p``-compressed in magnitude.
            Required, so every caller states the domain it hands over.
        method: Any :func:`estimate_smaps` method. ``"none"`` returns ``None``.
        out_size: ``(H, W)`` to resize onto when the maps do not already match.
        eps: Floor inside the RSS divide.
        **estimation_kwargs: ``kernel_size`` / ``acs_size`` / ``eigen_threshold``
            / ``maps_path``, as :func:`resolve_estimation_settings` returns them.

    Returns:
        ``(B, C, H, W)`` complex maps with unit coil-RSS, or ``None`` for
        ``method="none"``.
    """
    if method == "pinn":  # the SIREN fit runs autograd, which spectramr_io does not port
        return _pinn_calibrated(kspace, log_scaled, out_size, eps, estimation_kwargs)
    grid = tuple(kspace.shape[-2:])
    resize = out_size is not None and method not in ("none", "file") and tuple(out_size) != grid
    maps = calibrated_maps(
        kspace.detach(),
        log_scaled=log_scaled,
        method=method,
        out_size=None if resize else out_size,
        eps=eps,
        **estimation_kwargs,
    )
    return _resized_unit_rss(maps, out_size, eps) if resize else maps


def _pinn_calibrated(
    kspace: torch.Tensor,
    log_scaled: bool,
    out_size: tuple[int, int] | None,
    eps: float,
    estimation_kwargs: dict[str, object],
) -> torch.Tensor:
    if log_scaled:
        from spectramr.data.normalization.kspace_log import decompress_kspace_log

        kspace = decompress_kspace_log(kspace)
    smaps = estimate_smaps(kspace, method="pinn", acs_only=False, **estimation_kwargs).detach()  # type: ignore[arg-type,union-attr]
    return _resized_unit_rss(smaps, out_size, eps)


def _resized_unit_rss(
    smaps: torch.Tensor, out_size: tuple[int, int] | None, eps: float
) -> torch.Tensor:
    """Bilinear resize onto ``out_size`` when it differs, then unit coil-RSS (the order matters, #2213)."""
    if out_size is not None and tuple(smaps.shape[-2:]) != tuple(out_size):
        smaps = torch.complex(
            F.interpolate(smaps.real, size=out_size, mode="bilinear", align_corners=False),
            F.interpolate(smaps.imag, size=out_size, mode="bilinear", align_corners=False),
        )
    return smaps / torch.sqrt((smaps.abs() ** 2).sum(dim=1, keepdim=True) + eps)


_ESTIMATION_SUB_KNOBS = ("kernel_size", "acs_size", "eigen_threshold", "maps_path")


def _read(container: object, key: str) -> object | None:
    """Read ``key`` from a mapping *or* an attribute-bearing config node.

    The estimation block reaches this module as a Pydantic sub-model from the
    training strategies and as a plain ``dict`` from the inference strategies,
    which build themselves from a ``model_dump``.  One resolver has to accept
    both or the knob is honored on exactly one of the two paths — which is the
    defect this helper exists to close.
    """
    if isinstance(container, Mapping):
        return container.get(key)
    return getattr(container, key, None)


def resolve_estimation_settings(
    config: object, *, default: str = "power_iter"
) -> tuple[str, dict[str, object]]:
    """Resolve ``physics.coil_processing.estimation`` into ``estimate_smaps`` args.

    Returns ``(method, kwargs)`` ready to splat into :func:`estimate_smaps`.

    Every consumer that reaches for runtime sensitivity maps must go through
    here: an arm that declares ``method: espirit`` and gets ``power_iter``
    because one call site hardcoded a primitive is an advertised-but-unread
    knob (CLAUDE.md non-negotiable 8 / pitfall #15), and the resulting maps
    differ between the path that trained the network and the path that samples
    it.

    A configured ``"none"`` collapses to ``default`` rather than propagating,
    because every caller of this resolver is on a branch that *requires* maps —
    returning ``None`` there would degrade silently instead of conditioning.
    Sub-knobs left unset are omitted entirely so ``estimate_smaps``' own
    defaults apply.

    Args:
        config: The run config, or any node from which ``physics`` is reachable.
            Mappings and attribute-bearing objects are both accepted, and a
            missing block yields ``(default, {})``.
        default: Method to use when the block is absent or says ``"none"``.

    Returns:
        ``(method, kwargs)`` — ``kwargs`` holds only the sub-knobs actually set.
    """
    physics = _read(config, "physics")
    coil_processing = _read(physics, "coil_processing") if physics is not None else None
    estimation = _read(coil_processing, "estimation") if coil_processing is not None else None
    if estimation is None:
        return default, {}

    method = _read(estimation, "method")
    resolved = str(method) if method and method != "none" else default

    kwargs: dict[str, object] = {}
    for key in _ESTIMATION_SUB_KNOBS:
        value = _read(estimation, key)
        if value is not None:
            kwargs[key] = value
    return resolved, kwargs


def estimate_smaps_from_measurement(
    measurement: torch.Tensor, *, config: object, log_scaled: bool
) -> torch.Tensor | None:
    """Complex ``(B, C, H, W)`` coil maps calibrated from an undersampled measurement.

    The measurement-only estimator, shared by predict
    (``ColdDiffusionInferenceStrategy._estimate_smaps``) and by the validation
    scoring that reports measured-map metrics beside the primary ones. Both
    see only the acquired lines, so the ACS confinement inside
    :func:`estimate_smaps_calibrated` is the only thing keeping the aliased
    periphery out of the maps; no fully sampled reference is read.

    Args:
        measurement: Undersampled k-space, complex ``(B, C, H, W)`` or
            real/imag-interleaved ``(B, 2C, H, W)``. A one-channel real field is
            lifted to one complex coil.
        config: The run config; ``physics.coil_processing.estimation`` is
            resolved through :func:`resolve_estimation_settings`.
        log_scaled: Whether ``measurement`` is ``log1p``-compressed.

    Returns:
        Complex maps with unit coil-RSS, or ``None`` for ``method="none"``.
    """
    acs = measurement
    h, w = acs.shape[-2], acs.shape[-1]
    if not torch.is_complex(acs):
        b, c = acs.shape[0], acs.shape[1]
        if c // 2 < 1:
            acs = torch.complex(acs, torch.zeros_like(acs))
        else:
            acs = torch.view_as_complex(
                acs.view(b, c // 2, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
            )
    method, est_kwargs = resolve_estimation_settings(config)
    return estimate_smaps_calibrated(
        acs, log_scaled=log_scaled, method=method, out_size=(h, w), **est_kwargs
    )


def sense_gfactor_map(
    smaps: torch.Tensor,
    accel: int,
    *,
    axis: int = -2,
    noise_cov: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-pixel SENSE g-factor for uniform R along ``axis`` (phase-encode).

    ``g[p] = sqrt( (E^H Psi^-1 E)^-1[p,p] * (E^H Psi^-1 E)[p,p] )`` over the R
    folded pixels. Distinct, well-conditioned maps -> g~1; degenerate maps
    (identical across the folded set) -> g blows up = coil maps carry aliasing.

    Args:
        smaps: Complex maps ``(B, C, H, W)`` (RSS-normalized recommended).
        accel: Integer acceleration R along ``axis``. ``R<=1`` -> all-ones.
        axis: Phase-encode spatial axis (``-2``=H default, ``-1``=W).
        noise_cov: Optional ``(C, C)`` noise covariance Psi (default I).

    Returns:
        Real g-factor map ``(B, 1, H, W)``.
    """
    if smaps.dim() != 4:
        raise ValueError(f"Expected 4D smaps (B, C, H, W), got {smaps.dim()}D.")
    r = int(accel)
    b, _c, h, w = smaps.shape
    if r <= 1:
        return torch.ones(b, 1, h, w, device=smaps.device, dtype=torch.float32)
    if axis in (-1, 3):
        g = sense_gfactor_map(smaps.transpose(-1, -2).contiguous(), r, axis=-2, noise_cov=noise_cov)
        return g.transpose(-1, -2).contiguous()
    if axis not in (-2, 2):
        raise ValueError(f"axis must be a spatial axis (-2/-1), got {axis}.")
    if h % r != 0:
        raise ValueError(f"PE dim H={h} not divisible by accel R={r}.")
    hr = h // r
    idx = (
        torch.arange(hr, device=smaps.device)[:, None]
        + torch.arange(r, device=smaps.device)[None, :] * hr
    )  # (Hr, R) — the folded source rows per reduced pixel
    fold = smaps[:, :, idx, :].permute(0, 2, 4, 1, 3)  # (B, Hr, W, C, R)
    eh = fold.conj().transpose(-2, -1)  # (B, Hr, W, R, C)
    if noise_cov is not None:
        eh = eh @ torch.linalg.inv(noise_cov).to(eh.dtype)
    a = eh @ fold  # (B, Hr, W, R, R), Hermitian PSD
    # Invert via eigendecomposition with an eigenvalue floor — robust to the
    # singular (degenerate-map) case where LU hits a zero pivot; diag(A⁻¹)_kk =
    # Σ_j |V_kj|²/λ_j, which is eigenvector-phase invariant. Background pixels → g≈0.
    eigvals, eigvecs = hermitian_eigh(a)
    inv_eigvals = 1.0 / torch.clamp(eigvals, min=1e-8)
    diag_ai = (eigvecs.abs() ** 2 * inv_eigvals.unsqueeze(-2)).sum(dim=-1)
    diag_a = torch.diagonal(a, dim1=-2, dim2=-1).real
    g = torch.sqrt(torch.clamp(diag_ai * diag_a, min=0.0))  # (B, Hr, W, R)
    gmap = torch.zeros(b, h, w, device=smaps.device, dtype=torch.float32)
    gmap[:, idx.reshape(-1), :] = g.permute(0, 1, 3, 2).reshape(b, hr * r, w)
    return gmap.unsqueeze(1)


# ---------------------------------------------------------------------------
# S-map conditioning for k-space networks
# ---------------------------------------------------------------------------

#: Ceiling on the conditioning peak, as a multiple of the peak of the k-space
#: half it is concatenated with.  ``fft2c`` concentrates a smooth sensitivity map
#: into very few low-frequency bins, so the *peak* grows even though Parseval
#: fixes the RMS.  Note the RMS match is scale-invariant, so a globally huge map
#: is already neutralised by it — what this clamp bounds is *spectral
#: concentration*, the residual way a map can dominate the gradient.
#:
#: Measured on 4-coil analytic phantoms, sweeping resolution (64, 256), map
#: phase (present/absent) and acceleration (R = 1, 4, 8) -- 24 configurations.
#: Realistic smooth maps land at **1.02-1.33x** the reference peak, tightly
#: clustered and resolution-invariant (reference and map peaks scale together).
#: Only a perfectly uniform map -- one carrying no spatial encoding at all --
#: reaches 1.72-2.26x. 2.0 therefore leaves ~1.5x headroom over every realistic
#: map while still binding on a degenerate one, which is what a guard should do:
#: a ceiling that engages on every step is a distortion, not a guard.
#: Deliberately a documented constant and not a config knob: an unread/unstamped
#: knob would violate CLAUDE.md #15, and this is an invariant ("conditioning may
#: not dominate the data it conditions"), not a tuning dial.
SMAP_KSPACE_PEAK_RATIO = 2.0


def _interleaved_to_complex(x: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """View a real tensor laid out ``[R1, I1, R2, I2, ...]`` as complex.

    Args:
        x: Real tensor whose ``channel_dim`` interleaves real/imaginary parts.
        channel_dim: Axis holding the ``2 * C`` interleaved channels.

    Returns:
        Complex tensor with ``C`` channels on ``channel_dim``.

    Raises:
        ValueError: If ``channel_dim`` does not have an even extent.
    """
    n = x.shape[channel_dim]
    if n % 2 != 0:
        raise ValueError(
            f"Real-interleaved S-maps need an even channel count on dim "
            f"{channel_dim}, got {n} (shape {tuple(x.shape)})."
        )
    x = x.unflatten(channel_dim, (n // 2, 2))
    x = x.movedim(channel_dim + 1, -1).contiguous()
    return torch.view_as_complex(x)


def _complex_to_interleaved(z: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """Inverse of :func:`_interleaved_to_complex`.

    Args:
        z: Complex tensor.
        channel_dim: Axis whose ``C`` channels become ``2 * C`` interleaved.

    Returns:
        Real tensor laid out ``[R1, I1, R2, I2, ...]`` on ``channel_dim``.
    """
    x = torch.view_as_real(z)
    x = x.movedim(-1, channel_dim + 1).contiguous()
    return x.flatten(channel_dim, channel_dim + 1)


def _as_complex_field(x: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """Return ``x`` as a complex field regardless of its storage layout."""
    return x if torch.is_complex(x) else _interleaved_to_complex(x, channel_dim)


def _as_reference_field(x: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """Return ``x`` in a form whose ``.abs()`` is its physical magnitude.

    Unlike :func:`_as_complex_field` this never raises on an odd channel count.
    The reference is read for statistics only — an RMS and a peak — and is never
    converted back to its original layout, so a real tensor that cannot be an
    interleaved complex field is legitimately a **real** field with zero
    imaginary part: ``|x|`` and ``sqrt(mean(x**2))`` are the same quantities in
    the same units either way.  Single-channel k-space arms (``in_channels: 1``)
    reach this branch; the S-maps themselves keep the strict even-count
    requirement, because they *are* round-tripped.

    Args:
        x: Reference tensor, complex or real.
        channel_dim: Axis carrying the coil channels.

    Returns:
        ``x`` as complex when its layout admits it, else ``x`` unchanged.
    """
    if torch.is_complex(x):
        return x
    if x.shape[channel_dim] % 2 == 0:
        return _interleaved_to_complex(x, channel_dim)
    return x


def _per_sample(values: torch.Tensor, ndim: int) -> torch.Tensor:
    """Reshape a ``[B]`` reduction so it broadcasts against a ``ndim``-D tensor."""
    return values.reshape(-1, *([1] * (ndim - 1)))


#: One entry per map tensor a batch conditions on: the whole set and each reverse-loop chunk.
_SPECTRUM_MEMO: TensorMemo[torch.Tensor] = TensorMemo(slots=64)


def clear_smaps_spectrum_memo() -> None:
    """Release every memoised spectrum (validation calls this when its pass ends)."""
    _SPECTRUM_MEMO.clear()


@torch.compiler.disable
def smaps_kspace_spectrum(smaps: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor | None:
    """Step 1 of :func:`prepare_smaps_for_kspace_conditioning` for ``smaps``, memoised.

    The same ``fft2c`` of the same complex field that function computes when handed
    ``smaps``, keyed on the maps object, so a validation batch whose rungs and reverse
    steps condition on one map tensor transforms it once. ``None`` for maps carrying grad.
    Kept out of compiled graphs: the memo is Python state dynamo would specialise on.
    """
    if smaps.requires_grad and torch.is_grad_enabled():
        return None
    from .fft_ops import fft2c

    return _SPECTRUM_MEMO.get_or_compute(
        smaps, lambda: fft2c(_as_complex_field(smaps, channel_dim)), channel_dim
    )


def prepare_smaps_for_kspace_conditioning(
    smaps: torch.Tensor,
    reference: torch.Tensor,
    *,
    channel_dim: int = 1,
    peak_ratio: float = SMAP_KSPACE_PEAK_RATIO,
    eps: float = 1e-12,
    spectrum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make image-domain S-maps safe to concatenate onto a k-space model input.

    Coil sensitivity maps are estimated and stored **in image space**, but the
    k-space cold-diffusion networks concatenate them channel-wise onto a tensor
    that is **k-space**, then apply a single domain transform to the whole
    stack.  Either setting of ``force_pure_kspace`` therefore mistreats one half
    of the stack, and a convolution can only relate channels sharing an index —
    so an image-space sensitivity at pixel ``(x, y)`` gets aligned with the
    spatial frequency ``(kx, ky) = (x, y)``.  That correspondence is meaningless
    and destroys exactly the spatial encoding the maps exist to supply.

    Three things happen here, in order:

    1. **Domain.**  ``fft2c`` (never raw ``torch.fft``; CLAUDE.md #2) moves the
       maps into k-space.  This is not merely consistency: multiplication in
       image space is convolution in k-space, so S-map spectra *are* the
       GRAPPA-style interpolation kernels a k-space network can act on.
    2. **Level.**  Per sample, the maps are rescaled so their RMS matches the
       reference half.  ``norm="ortho"`` makes ``fft2c`` unitary (Parseval), so
       the *RMS* is unchanged by step 1 — but unit-magnitude maps still sit
       roughly an order of magnitude above the k-space periphery, which is
       where nearly all of the plane lives.
    3. **Amplitude.**  Per sample, a phase-preserving magnitude clamp caps the
       conditioning at ``peak_ratio`` times the reference peak, so a
       pathological map cannot dominate the gradient.

    ``reference`` is the k-space half the maps are concatenated with — the only
    tensor available identically at train, validation and inference time, and
    the one "homogeneous levels" is actually about.  A consequence worth
    knowing: under cold diffusion the reference loses energy as ``t`` grows, so
    the conditioning is scaled down in step with it, and at a fully-masked
    ``t = T`` it goes to zero along with the data.

    Args:
        smaps: Sensitivity maps in **image space**, complex or real-interleaved
            (``[R1, I1, R2, I2, ...]`` on ``channel_dim``).
        reference: The k-space tensor the maps will be concatenated onto, in
            either layout.  Read for statistics only, so an odd real channel
            count is accepted here (it is a real field) even though the same
            layout is rejected for ``smaps``.
        channel_dim: Axis carrying the coil channels (1 for ``[B, C, H, W]``,
            2 for ``[B, D, C, H, W]``).
        peak_ratio: Clamp ceiling as a multiple of the reference peak.
        eps: Division guard.
        spectrum: Step 1 already done, from :func:`smaps_kspace_spectrum` of the
            complex maps ``smaps`` lays out; ``smaps`` then sets only the output layout.

    Returns:
        ``(prepared, scale)`` — ``prepared`` has the dtype, layout and shape of
        ``smaps``; ``scale`` is the per-sample RMS gain applied in step 2, a
        ``[B]`` tensor left **on device** so callers can stamp it into
        provenance without an ``.item()`` sync (CLAUDE.md #9).

    Raises:
        ValueError: If ``peak_ratio`` is not positive, or ``smaps`` is
            real-interleaved with an odd channel count.
    """
    if peak_ratio <= 0:
        raise ValueError(f"peak_ratio must be > 0, got {peak_ratio}.")

    from .fft_ops import fft2c

    was_complex = torch.is_complex(smaps)
    orig_dtype = smaps.dtype

    ref_c = _as_reference_field(reference, channel_dim)

    # 1. Domain: image space -> k-space (centred, orthonormal).
    smaps_k = fft2c(_as_complex_field(smaps, channel_dim)) if spectrum is None else spectrum

    # 2. Level: per-sample RMS match against the half it rides next to.
    ref_rms = ref_c.abs().pow(2).flatten(1).mean(dim=1).sqrt()
    smap_rms = smaps_k.abs().pow(2).flatten(1).mean(dim=1).sqrt()
    scale = ref_rms / (smap_rms + eps)
    smaps_k = smaps_k * _per_sample(scale, smaps_k.dim()).to(smaps_k.dtype)

    # 3. Amplitude: phase-preserving magnitude clamp against the reference peak.
    cap = _per_sample(peak_ratio * ref_c.abs().flatten(1).amax(dim=1), smaps_k.dim())
    attenuation = torch.clamp(cap / (smaps_k.abs() + eps), max=1.0)
    smaps_k = smaps_k * attenuation.to(smaps_k.dtype)

    if was_complex:
        prepared = smaps_k.to(orig_dtype)
    else:
        prepared = _complex_to_interleaved(smaps_k, channel_dim).to(orig_dtype)
    return prepared, scale


__all__ = [
    "SMAP_KSPACE_PEAK_RATIO",
    "clear_smaps_spectrum_memo",
    "coil_combine_sense",
    "coil_support",
    "create_synthetic_csm",
    "espirit_acs_window",
    "espirit_min_acs_size",
    "estimate_acs_hanning_csm",
    "estimate_csm_espirit",
    "estimate_csm_pinn",
    "estimate_csm_power_iter",
    "estimate_csm_rss",
    "estimate_smaps",
    "estimate_smaps_calibrated",
    "estimate_smaps_from_measurement",
    "extract_acs_region",
    "load_csm_from_file",
    "prepare_smaps_for_kspace_conditioning",
    "resolve_estimation_settings",
    "smaps_kspace_spectrum",
    "sense_denominator",
    "sense_gfactor_map",
    "validate_csm",
]
