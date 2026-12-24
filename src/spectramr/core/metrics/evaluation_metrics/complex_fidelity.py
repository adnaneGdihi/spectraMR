"""Complex-image fidelity metrics: log-filtered HFEN, IPEN and phase MSE."""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spectramr.core.metrics.complex_input import as_phase_bearing
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.sample_aggregation import SAMPLE_AXIS_MIN_NDIM
from spectramr.core.types import Image, Tensor


def apply_log_filter(
    pred: torch.Tensor, target: torch.Tensor, sigma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Layer of Gaussian filter to both inputs."""

    kernel_size = int(2 * np.ceil(3 * sigma) + 1)
    ax = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0, device=pred.device)
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    sigma_sq = sigma**2
    r_sq = xx**2 + yy**2
    kernel = (
        -1.0
        / (np.pi * sigma_sq**2)
        * (1.0 - r_sq / (2.0 * sigma_sq))
        * torch.exp(-r_sq / (2.0 * sigma_sq))
    )
    kernel = kernel - kernel.mean()
    kernel = kernel.unsqueeze(0).unsqueeze(0).to(pred.dtype)

    padding = kernel_size // 2
    h, w = pred.shape[-2], pred.shape[-1]
    pred_flat = pred.reshape(-1, 1, h, w)
    target_flat = target.reshape(-1, 1, h, w)

    log_pred = F.conv2d(pred_flat, kernel, padding=padding)
    log_target = F.conv2d(target_flat, kernel, padding=padding)

    return log_pred.reshape(*pred.shape), log_target.reshape(*target.shape)


@register_metric("complex_hfen", requires_complex=True)
class ComplexHFEN(BaseMetric):
    """Calculates HFEN on complex data to capture phase edge artifacts."""

    def compute_metric(
        self, preds: torch.Tensor, target: torch.Tensor, sigma: float = 1.5, **kwargs: Any
    ) -> torch.Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        # Ensure 4D
        if preds.dim() == 3:
            preds = preds.unsqueeze(1)  # [B, 1, H, W]
            target = target.unsqueeze(1)
        preds = as_phase_bearing("complex_hfen", preds, "prediction")
        target = as_phase_bearing("complex_hfen", target, "target")

        # Apply LoG to Real and Imag
        log_pred_real, log_target_real = apply_log_filter(preds.real, target.real, sigma)
        log_pred_imag, log_target_imag = apply_log_filter(preds.imag, target.imag, sigma)

        diff_real = log_pred_real - log_target_real
        diff_imag = log_pred_imag - log_target_imag

        numerator = torch.sqrt(torch.sum(diff_real**2 + diff_imag**2))
        denominator = torch.sqrt(torch.sum(log_target_real**2 + log_target_imag**2)) + 1e-10

        return numerator / denominator


@register_metric("ipen", requires_complex=True)
class IPEN(BaseMetric):
    """Image Phase Error Norm (IPEN)."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        # No Fourier fallback: the phase of a magnitude image is not a phase error.
        preds = as_phase_bearing("ipen", preds, "prediction")
        target = as_phase_bearing("ipen", target, "target")

        phi_pred = torch.angle(preds)
        phi_gt = torch.angle(target)

        # Robust angular difference
        diff = phi_pred - phi_gt
        diff = (diff + torch.pi) % (2 * torch.pi) - torch.pi

        numerator = torch.norm(diff)
        denominator = torch.norm(phi_gt) + 1e-10

        return numerator / denominator


@register_metric("phase_mse", requires_complex=True)
class PhaseMSE(BaseMetric):
    """Mean squared wrapped phase error per slice's tissue, averaged over slices (lower is better).

    A pixel counts when ``|target| > relative_threshold * max|target|`` of its own slice, so
    the support does not move with the data scale or with the batch-mates. The batch value
    is the mean of the per-slice means over slices with any such pixel; NaN when none has.
    """

    def __init__(self, relative_threshold: float = 0.05, device: str | torch.device = "cpu"):
        """Args: relative_threshold: support cut as a fraction of each slice's target peak."""
        super().__init__(device)
        self.relative_threshold = relative_threshold

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Per-slice masked phase MSE, then the mean over slices with a support.

        Args:
            preds: Complex prediction (or ``[B, 2, H, W]`` real/imag).
            target: Complex reference, same layout.

        Returns:
            0-d tensor, NaN when no slice has a support.
        """
        preds = preds.to(self.device)
        target = target.to(self.device)

        # No Fourier fallback: the phase of a magnitude image is not a phase error.
        pred_c = as_phase_bearing("phase_mse", preds, "prediction")
        target_c = as_phase_bearing("phase_mse", target, "target")

        diff = torch.angle(torch.exp(1j * (torch.angle(pred_c) - torch.angle(target_c))))
        n = target_c.shape[0] if target_c.ndim >= SAMPLE_AXIS_MIN_NDIM else 1
        t_mag = target_c.abs().reshape(n, -1)
        sq = diff.reshape(n, -1) ** 2
        peak = t_mag.amax(dim=1, keepdim=True)
        support = t_mag > self.relative_threshold * peak
        count = support.sum(dim=1)
        per_slice = torch.where(support, sq, 0).sum(dim=1) / count.clamp_min(1)
        defined = (count > 0) & (peak.squeeze(1) > 0)
        n_defined = defined.sum()
        value = torch.where(defined, per_slice, 0).sum() / n_defined.clamp_min(1)
        return torch.where(n_defined > 0, value, float("nan"))
