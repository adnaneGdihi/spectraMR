r"""Noise scale of one scan from the coil null space.

``coil_subspace`` SCORES a reconstruction against a known :math:`\Sigma_n`; the full-matrix
:math:`\Sigma_n` fit is ``spectramr_io``'s (:mod:`~spectramr.infrastructure.physics.scan_coil_calibration`).
This module keeps the scalar :math:`\sigma` a training step can afford.

A physical image is rank one in coil space, so :math:`P_q^{\perp}y_q` is pure noise however
bright the anatomy is: about 75% of the noise energy of the committed M4Raw covariance lands in
the 3-D null space and none of the signal does.
"""

from __future__ import annotations

import torch

__all__ = [
    "sigma_from_coil_nullspace",
    "sigma_from_kspace_batch",
]


def sigma_from_coil_nullspace(
    coil_images: torch.Tensor,
    maps: torch.Tensor,
    *,
    eps: float = 1e-6,
    fraction: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""The scalar magnitude :math:`\sigma` of the noise, from the coil null space.

    :func:`estimate_covariance_from_nullspace` fits the whole matrix and needs a
    per-pixel projector, which is a ``(B, H, W, C, C)`` tensor. A consumer that
    only wants a scalar -- Robust SSDU's ``noise_std``, which is one number --
    does not need it: for an idempotent :math:`P^{\perp}`,

    .. math::

        \mathbb{E}\lVert P_q^{\perp}y_q\rVert^2
            = \operatorname{trace}(\Sigma_nP_q^{\perp})
            \approx \sigma^2(C-k),

    and :math:`\lVert P^{\perp}y\rVert^2=\lVert y\rVert^2-\lvert\langle\hat
    s,y\rangle\rvert^2`, so the projector is never formed. Cost is
    :math:`O(BCHW)` -- measured at 2-4 ms for a ``(1, 4, 256, 256)`` slice,
    against ~0.8 s for the eigendecomposition -- which is what makes it callable
    from a training step at all (non-negotiable 9).

    **Accuracy.** Against a known :math:`\Sigma_n` on synthetic 4-coil data,
    across 0.5x-4x the committed M4Raw noise level: 0.4% with exact maps, and a
    **1.5-7% HIGH** bias with ESPIRiT-estimated ones, because map error leaks a
    little signal into the measured residual. The bias direction is known and
    stable, so a consumer that must not over-inject can scale it down.

    Args:
        coil_images: ``[B, C, H, W]`` complex, in the IMAGE domain -- the rank-one
            coil model this rests on does not hold in k-space.
        maps: ``[B, C, H, W]`` complex sensitivities.
        eps: floor on the map norm before normalising.
        fraction: optional ``(B,)`` phase-encode fraction each sample's image
            was formed from; each sample's mean residual is divided by it,
            since zero-filled k-space leaves ``f * sigma^2`` per pixel.

    Only pixels where the maps are non-zero enter the mean. ESPIRiT zeroes the
    maps below its eigenvalue threshold, and there the "residual" is the whole
    of ``||y||^2`` (C noise dimensions) while the division is by ``C - 1``.

    Returns:
        A ``(B,)`` tensor, one magnitude :math:`\sigma` per sample (per-component
        :math:`\sigma/\sqrt2` for a circular complex draw). A batch mixes slices of
        different subjects and contrasts whose normalised noise levels differ by an
        order of magnitude, so one pooled value over-injects the quiet ones.
    """
    if not torch.is_complex(maps):
        raise ValueError(
            "sigma_from_coil_nullspace needs COMPLEX sensitivities, got "
            f"{maps.dtype}. A magnitude map makes the projector real, which "
            "leaves the phase half of the null space in the residual and biases "
            "sigma high by a factor this correction cannot see."
        )
    if coil_images.shape != maps.shape:
        raise ValueError(
            f"coil images {tuple(coil_images.shape)} and maps {tuple(maps.shape)} "
            "disagree; the projector is per-pixel and per-coil."
        )
    num_coils = coil_images.shape[1]
    if num_coils < 2:
        raise ValueError(
            f"sigma_from_coil_nullspace needs at least 2 coils, got {num_coils}. "
            "With one coil the null space is empty and there is no pure-noise "
            "component to measure."
        )
    norm2 = maps.abs().pow(2).sum(1, keepdim=True)
    unit = maps / norm2.sqrt().clamp(min=eps)
    projection = (unit.conj() * coil_images).sum(1)
    residual = (coil_images.abs().pow(2).sum(1) - projection.abs().pow(2)).clamp(min=0.0)
    on_support = (norm2.squeeze(1) > eps**2).to(residual.dtype)
    # A slice with no map support has no null space to read; its count is floored
    # so it reads 0 rather than NaN (such slices are counted before launch, #2545).
    per_sample = (residual * on_support).sum(dim=(-2, -1)) / on_support.sum(dim=(-2, -1)).clamp(
        min=1.0
    )
    if fraction is not None:
        per_sample = per_sample / fraction.to(residual.dtype)
    return (per_sample / (num_coils - 1)).sqrt()


def sigma_from_kspace_batch(
    kspace: torch.Tensor,
    maps: torch.Tensor | None,
    *,
    support_policy: str | None = None,
    acquired: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Per-sample magnitude :math:`\sigma`, ``(B,)``, from k-space and the coil maps.

    The batch-shaped wrapper around :func:`sigma_from_coil_nullspace`: it pairs
    real-interleaved channels, moves to the image domain through the physics
    SSOT (the rank-one coil model does not hold in k-space), and refuses the
    inputs that would make the answer quietly wrong.

    ``support_policy`` (:mod:`~spectramr.infrastructure.physics.pe_support`)
    decides which phase-encode columns form the image and corrects the result
    for their fraction: ``band`` requires one contiguous band per sample,
    ``acs`` restricts a non-band sample to its central run and drops the central quarter
    of the readout (dim -2), where the signal that leaks into the null space sits (an
    object with hard edges keeps some leak at high readout frequencies). ``None`` (the
    default, kept for the existing caller) uses every column uncorrected, which
    is exact only for fully sampled k-space: zero-filled columns bias it low by
    :math:`\sqrt f`, and scattered undersampling aliases signal into the null
    space and biases it high.

    ``acquired`` is the sampling mask the caller already holds. Under a ``support_policy``
    it replaces the read of the support off the data, which mistakes an exactly-zero
    sample inside an acquired line for a 2-D mask (see
    :func:`~spectramr.infrastructure.physics.pe_support.batch_fit_columns`).

    Raises rather than falling back to a declared constant. A consumer asks for
    this because the constant is what it does not trust; substituting it on a
    missing map would answer a question nobody asked (pitfall #9).
    """
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    if maps is None:
        raise ValueError(
            "a self-calibrated sigma needs complex coil sensitivities in the "
            "batch, and none arrived. Declare the `espirit_sensitivity` transform "
            "under data.processing.transforms and serve the coils uncompressed "
            "(data.coils.processing_mode: none)."
        )
    if not torch.is_complex(kspace):
        channels = kspace.shape[1]
        if channels % 2 != 0:
            raise ValueError(
                f"a self-calibrated sigma needs complex or real/imag-interleaved "
                f"coil k-space, got {channels} channels. An odd count means the "
                "coils were already combined, and a combination destroys the coil "
                "vector the null space is measured in."
            )
        paired = kspace.view(kspace.shape[0], channels // 2, 2, *kspace.shape[-2:])
        kspace = torch.complex(paired[:, :, 0], paired[:, :, 1])
    if support_policy is None:
        return sigma_from_coil_nullspace(ifft2c(kspace), maps)
    from spectramr.infrastructure.physics.pe_support import batch_fit_columns

    columns, fraction = batch_fit_columns(kspace, support_policy, acquired=acquired)
    kept = kspace * columns[:, None, None, :].to(kspace.dtype)
    if support_policy == "acs":
        # A narrow ACS band blurs signal into the null space. Signal sits at low readout
        # frequencies and noise does not, so the central quarter of the readout is dropped.
        height = kspace.shape[-2]
        readout = torch.ones(height, dtype=torch.bool, device=kspace.device)
        readout[height // 2 - height // 8 : height // 2 + height // 8] = False
        kept = kept * readout[:, None].to(kspace.dtype)
        fraction = fraction * (height - 2 * (height // 8)) / height
    images = ifft2c(kept)
    return sigma_from_coil_nullspace(images, maps, fraction=fraction)
