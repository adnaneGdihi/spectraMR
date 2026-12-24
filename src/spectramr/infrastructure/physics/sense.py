"""SENSE (Sensitivity Encoding) physics operations for MRI reconstruction.

Provides explicit SENSE-manifold projections,
bypassing SVD dimensionality reduction in favor of raw physical coil data
combined with optimal spatial matched filtering.
"""

from typing import ClassVar

import torch
import torch.nn as nn


class SENSESubspaceProjector(nn.Module):
    """Orthogonally projects hallucinated multi-coil k-space onto the physical SENSE manifold.

    Forces neural network outputs to respect the hardware geometries of the
    receive coils by applying Adjoint -> Forward SENSE combinations.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(self):
        super().__init__()

    def forward(
        self, kspace_pred: torch.Tensor, smaps: torch.Tensor, *, log_scaled: bool = False
    ) -> torch.Tensor:
        """Project multi-coil k-space onto true SENSE subspace.

        The projection is linear-domain physics: a true multi-coil image is
        ``s_c * m`` at every pixel, and only on linear k-space does the inverse
        FFT return those coil images. On ``log1p``-compressed k-space it changed an
        exact prediction by NRMSE 0.46 (#2488), so ``log_scaled`` input is
        decompressed, projected and compressed again.

        Args:
            kspace_pred: K-space output from network [B, C, H, W] (real-stacked or complex)
            smaps: Spatial coil sensitivity maps [B, C, H, W] (real-stacked or complex)
            log_scaled: Whether ``kspace_pred`` is ``log1p``-compressed in magnitude.

        Returns:
            Projected k-space [B, C, H, W] mathematically consistent with coil geometries."""
        if log_scaled:
            from spectramr.data.normalization.kspace_log import (
                compress_kspace_log,
                decompress_kspace_log,
            )

            linear = decompress_kspace_log(kspace_pred, channel_dim=1)
            return compress_kspace_log(self.forward(linear, smaps), channel_dim=1)

        # Ensure smaps and kspace are complex for FFT ops
        is_real_stacked = False
        k_pred_comp = kspace_pred
        s_comp = smaps

        if not torch.is_complex(kspace_pred):
            is_real_stacked = True
            b, c, h, w = kspace_pred.shape
            c_comp = c // 2
            k_pred_comp = torch.view_as_complex(
                kspace_pred.view(b, c_comp, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
            )

        if not torch.is_complex(smaps):
            b, c, h, w = smaps.shape
            c_comp = c // 2
            s_comp = torch.view_as_complex(
                smaps.view(b, c_comp, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
            )

        # 1. Normalize S-maps so Sum(|S_c|^2) = 1 (Energy preservation)
        rss = torch.sqrt(torch.sum(s_comp.abs() ** 2, dim=1, keepdim=True) + 1e-8)
        smaps_norm = s_comp / rss

        from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

        # 2. Transform to spatial domain
        img_coils = ifft2c(k_pred_comp)

        # 3. SENSE-Adjoint: Collapse to optimal physical magnetization
        img_combined = torch.sum(img_coils * smaps_norm.conj(), dim=1, keepdim=True)

        # 4. SENSE-Forward: Re-expand to ideal multi-coil images
        img_coils_projected = img_combined * smaps_norm

        # 5. Return to K-Space
        kspace_projected = fft2c(img_coils_projected)

        if is_real_stacked:
            b, c_comp, h, w = kspace_projected.shape
            # Return identical format
            kspace_projected = (
                torch.view_as_real(kspace_projected)
                .permute(0, 1, 4, 2, 3)
                .reshape(b, c_comp * 2, h, w)
            )

        return kspace_projected
