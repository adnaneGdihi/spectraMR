"""Structural similarity metrics: GMSD, FSIM and VIF."""

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.metrics.data_range_contract import QuantileScaleContract
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.evaluation_metrics.image_data_range import resolve_image_data_range
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.sample_aggregation import per_sample_flat
from spectramr.core.types import Image, Tensor
from spectramr.core.volume_layout import fold_depth_into_batch


@register_metric("gmsd")
class GMSD(BaseMetric):
    """Gradient Magnitude Similarity Deviation (GMSD)."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        (preds, target), _ = fold_depth_into_batch(preds, target)
        if preds.dim() == 3:
            preds = preds.unsqueeze(0)
            target = target.unsqueeze(0)
        if preds.dim() == 2:
            preds = preds.unsqueeze(0).unsqueeze(0)
            target = target.unsqueeze(0).unsqueeze(0)

        hx = (
            torch.tensor([[1 / 3, 0, -1 / 3]] * 3, device=preds.device, dtype=preds.dtype)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        hy = hx.transpose(2, 3)

        pred_gx = F.conv2d(preds, hx, padding=1)
        pred_gy = F.conv2d(preds, hy, padding=1)
        target_gx = F.conv2d(target, hx, padding=1)
        target_gy = F.conv2d(target, hy, padding=1)

        pred_gm = torch.sqrt(pred_gx**2 + pred_gy**2 + 1e-6)
        target_gm = torch.sqrt(target_gx**2 + target_gy**2 + 1e-6)

        c = 0.0026
        gms = (2 * pred_gm * target_gm + c) / (pred_gm**2 + target_gm**2 + c)
        return torch.std(gms)


def _eight_bit_constant_scale(
    target: Tensor,
    data_range: float | None,
    scale_contract: QuantileScaleContract | None,
    *,
    metric_name: str,
) -> float:
    """Factor that carries a constant published for 8-bit images to this data.

    FSIM's ``T1``/``T2`` and VIF's ``sigma_n^2`` are intensity-squared quantities
    quoted for a 255 range. Left unscaled on ``[0, 1]`` data they exceed every
    term they stabilise and the metric stops responding to the image.
    """
    dr = resolve_image_data_range(
        target, data_range, metric_name=metric_name, contract=scale_contract
    )
    return (float(dr) / 255.0) ** 2


@register_metric("fsim")
class FSIM(BaseMetric):
    """Feature Similarity Index (FSIM)."""

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        data_range: float | None = None,
        scale_contract: QuantileScaleContract | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """FSIM; ``data_range`` / ``scale_contract`` as in :func:`resolve_image_data_range`."""
        preds = preds.to(self.device)
        target = target.to(self.device)
        scale = _eight_bit_constant_scale(target, data_range, scale_contract, metric_name="fsim")

        (preds, target), _ = fold_depth_into_batch(preds, target)
        if preds.dim() == 3:
            preds = preds.unsqueeze(0)
            target = target.unsqueeze(0)
        if preds.dim() == 2:
            preds = preds.unsqueeze(0).unsqueeze(0)
            target = target.unsqueeze(0).unsqueeze(0)

        sobel_x = (
            torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                dtype=preds.dtype,
                device=preds.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
        sobel_y = (
            torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                dtype=preds.dtype,
                device=preds.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        grad_pred_x = F.conv2d(preds, sobel_x, padding=1)
        grad_pred_y = F.conv2d(preds, sobel_y, padding=1)
        grad_target_x = F.conv2d(target, sobel_x, padding=1)
        grad_target_y = F.conv2d(target, sobel_y, padding=1)

        gm_pred = torch.sqrt(grad_pred_x**2 + grad_pred_y**2 + 1e-6)
        gm_target = torch.sqrt(grad_target_x**2 + grad_target_y**2 + 1e-6)

        T1 = 0.85 * scale
        T2 = 160 * scale

        sim_g = (2 * gm_pred * gm_target + T1) / (gm_pred**2 + gm_target**2 + T1)

        pc_pred = torch.abs(preds)
        pc_target = torch.abs(target)
        sim_pc = (2 * pc_pred * pc_target + T2) / (pc_pred**2 + pc_target**2 + T2)

        weights = torch.maximum(pc_pred, pc_target)
        # Each sample is pooled over its own support, then the batch is averaged.
        pooled = per_sample_flat(sim_g * sim_pc * weights).sum(dim=1)
        fsim = pooled / (per_sample_flat(weights).sum(dim=1) + 1e-10)

        return torch.clamp(fsim, 0, 1).mean()


@register_metric("vif")
class VIF(BaseMetric):
    """Visual Information Fidelity (VIF) - Multi-scale."""

    def __init__(
        self, num_scales: int = 4, sigma_nsq: float = 2.0, device: str | torch.device = "cpu"
    ) -> None:
        super().__init__(device)
        self.num_scales = num_scales
        self.sigma_nsq = sigma_nsq

        # Create Gaussian kernel for filtering
        kernel_size = 11
        sigma = 1.5
        ax = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        self.register_buffer("kernel", kernel.unsqueeze(0).unsqueeze(0))
        self.padding = kernel_size // 2

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        data_range: float | None = None,
        scale_contract: QuantileScaleContract | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """VIF; ``data_range`` / ``scale_contract`` as in :func:`resolve_image_data_range`."""
        preds = preds.to(self.device)
        target = target.to(self.device)
        sigma_nsq = self.sigma_nsq * _eight_bit_constant_scale(
            target, data_range, scale_contract, metric_name="vif"
        )

        (preds, target), _ = fold_depth_into_batch(preds, target)
        if preds.dim() == 3:
            preds = preds.unsqueeze(0)
            target = target.unsqueeze(0)

        kernel = self.kernel.to(preds.dtype).to(preds.device)
        # Per-sample information sums; the batch score is the mean of the ratios.
        num = preds.new_zeros(preds.shape[0])
        den = preds.new_zeros(preds.shape[0])

        for scale in range(self.num_scales):
            if scale > 0:
                preds = F.avg_pool2d(preds, 2)
                target = F.avg_pool2d(target, 2)

            if preds.shape[-1] < 11 or preds.shape[-2] < 11:
                break

            mu_p = F.conv2d(preds, kernel, padding=self.padding)
            mu_t = F.conv2d(target, kernel, padding=self.padding)

            sigma_p_sq = F.conv2d(preds**2, kernel, padding=self.padding) - mu_p**2
            sigma_t_sq = F.conv2d(target**2, kernel, padding=self.padding) - mu_t**2
            sigma_pt = F.conv2d(preds * target, kernel, padding=self.padding) - mu_p * mu_t

            sigma_p_sq = torch.clamp(sigma_p_sq, min=1e-10)
            sigma_t_sq = torch.clamp(sigma_t_sq, min=1e-10)

            g = sigma_pt / (sigma_t_sq + 1e-10)
            sv_sq = sigma_p_sq - g * sigma_pt
            sv_sq = torch.clamp(sv_sq, min=1e-10)

            num = num + per_sample_flat(
                torch.log10(1 + g**2 * sigma_t_sq / (sv_sq + sigma_nsq))
            ).sum(dim=1)
            den = den + per_sample_flat(torch.log10(1 + sigma_t_sq / sigma_nsq)).sum(dim=1)

        vif = num / (den + 1e-10)
        return torch.clamp(vif, 0, 1).mean()
