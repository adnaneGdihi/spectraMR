"""Stages 0-2: coil RSS, motion on the anatomy only, marker embedding."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def embed_markers(
    self,
    clean_anatomy: torch.Tensor,
    coil_sensitivities: torch.Tensor | None,
    cf: float,
    degradation_only: bool,
    depth: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = clean_anatomy.device
    # ────────────────────────────────────────────────────
    # STEP 0: Multi-coil → image-space conversion (RSS)
    # ────────────────────────────────────────────────────
    _is_multicoil = coil_sensitivities is not None and clean_anatomy.shape[1] > 1
    if _is_multicoil:
        rss_anatomy = torch.sqrt((clean_anatomy.abs() ** 2).sum(dim=1, keepdim=True) + 1e-8)
        rss_complex = rss_anatomy.to(torch.complex64)
    else:
        rss_complex = None

    # ────────────────────────────────────────────────────
    # STEP 1: Motion → anatomy ONLY (brain moves)
    # ────────────────────────────────────────────────────
    if self.enable_motion:
        anatomy_kspace = fft2c(clean_anatomy)
        if depth is not None and self.coherent_3d_motion:
            # One motion trajectory per
            # subject. Compute the motion's k-space modulation on a
            # uniform probe per subject, then broadcast across D slices.
            # This is exact for phase-only motions (rigid w/o rotation,
            # periodic, random_shot) and approximate for elastic /
            # rigid-with-rotation (image-space resampling).
            _, _, _Hk, _Wk = anatomy_kspace.shape  # noqa: N806
            B = anatomy_kspace.shape[0] // depth
            probe = torch.ones(
                B,
                1,
                _Hk,
                _Wk,
                dtype=anatomy_kspace.dtype,
                device=device,
            )
            mod_factor = self._apply_motion(probe, cf)  # [B, 1, H, W]
            # Broadcast across the D-slice / C-channel axes.
            ksp_5d = anatomy_kspace.view(B, depth, anatomy_kspace.shape[1], _Hk, _Wk)
            anatomy_kspace = (ksp_5d * mod_factor.unsqueeze(1)).view(
                B * depth, anatomy_kspace.shape[1], _Hk, _Wk
            )
        else:
            anatomy_kspace = self._apply_motion(anatomy_kspace, cf)
        motion_corrupted = ifft2c(anatomy_kspace)
    else:
        motion_corrupted = clean_anatomy

    # ────────────────────────────────────────────────────
    # STEP 2: Embed markers (markers are fixed in scanner coords)
    # ────────────────────────────────────────────────────
    # degradation_only: skip marker embedding entirely — used when the
    # twin runs as a transversal data-pipeline degradation for non-VF
    # experiments (no fiducials), so the corruption pipeline operates on
    # the bare anatomy. marker_prior is a zero placeholder to preserve
    # the 3-tuple return contract.
    if degradation_only:
        joint_image = motion_corrupted
        joint_clean = clean_anatomy
        marker_prior = torch.zeros_like(motion_corrupted[:, :1])
    elif _is_multicoil:
        if self.enable_motion:
            rss_motion = torch.sqrt(
                (motion_corrupted.abs() ** 2).sum(dim=1, keepdim=True) + 1e-8
            ).to(torch.complex64)
        else:
            rss_motion = rss_complex

        _rss_joint, marker_prior = self.embedder(rss_motion)
        joint_image, _ = self.embedder(motion_corrupted, coil_sensitivities=coil_sensitivities)
        joint_clean, _ = self.embedder(clean_anatomy, coil_sensitivities=coil_sensitivities)
    else:
        joint_image, marker_prior = self.embedder(motion_corrupted)
        joint_clean, _ = self.embedder(clean_anatomy)

    return joint_image, marker_prior, joint_clean
