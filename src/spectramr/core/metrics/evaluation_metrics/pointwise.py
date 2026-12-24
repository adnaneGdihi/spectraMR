"""Pointwise and global-statistic full-reference metrics."""

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.sample_aggregation import per_sample_flat
from spectramr.core.types import Image, Tensor
from spectramr.core.volume_layout import fold_depth_into_batch


@register_metric("mse")
class MSE(BaseMetric):
    """Mean Squared Error.

    .. math::

        MSE = \\frac{1}{N} \\sum_{i=1}^{N} |x_i - y_i|^2
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        return torch.mean(torch.abs(preds - target) ** 2)


@register_metric("mae")
class MAE(BaseMetric):
    """Mean Absolute Error.

    .. math::

        MAE = \\frac{1}{N} \\sum_{i=1}^{N} |x_i - y_i|
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        return torch.mean(torch.abs(preds - target))


@register_metric("rmse")
class RMSE(BaseMetric):
    """Root Mean Squared Error.

    .. math::

        RMSE = \\sqrt{\\frac{1}{N} \\sum_{i=1}^{N} |x_i - y_i|^2}
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        mse = torch.mean(torch.abs(preds - target) ** 2)
        return torch.sqrt(mse)


@register_metric("nmse")
class NMSE(BaseMetric):
    """Normalized Mean Squared Error."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        # Per sample, then averaged (sample_aggregation): a pooled ratio lets the
        # brightest target set the denominator for the whole batch.
        preds_flat = per_sample_flat(preds)
        target_flat = per_sample_flat(target)
        mse = (preds_flat - target_flat).abs().pow(2).mean(dim=1)
        norm = target_flat.abs().pow(2).mean(dim=1)
        # An empty target has no energy to normalise by: it scores its plain MSE,
        # as NRMSE does for a zero range, instead of mse * 1e10.
        empty = norm < 1e-10
        return torch.where(empty, mse, mse / norm.clamp_min(1e-10)).mean()


@register_metric("nrmse")
class NRMSE(BaseMetric):
    """Normalized Root Mean Squared Error."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        # Per sample, then averaged: a ratio of batch-level reductions makes the
        # score depend on how the loader grouped the images (sample_aggregation).
        preds_flat = per_sample_flat(preds)
        target_flat = per_sample_flat(target)
        rmse = (preds_flat - target_flat).abs().pow(2).mean(dim=1).sqrt()

        # Normalised by each target's own dynamic range (max - min), like
        # scikit-image's NRMSE; the energy-normalised variant is ``NMSE``.
        mag = target_flat.abs() if torch.is_complex(target_flat) else target_flat
        data_range = mag.amax(dim=1) - mag.amin(dim=1)

        # ``where``, not ``if``: a branch on a device scalar is a host sync per call.
        return torch.where(data_range < 1e-10, rmse, rmse / data_range).mean()


@register_metric("gradient_error")
class GradientError(BaseMetric):
    """Gradient-based Error."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        (preds, target), _ = fold_depth_into_batch(preds, target)

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)

        if preds.size(1) > 1:
            sobel_x = sobel_x.repeat(preds.size(1), 1, 1, 1)
            sobel_y = sobel_y.repeat(preds.size(1), 1, 1, 1)

        g_pred_x = F.conv2d(preds, sobel_x, padding=1, groups=preds.size(1))
        g_pred_y = F.conv2d(preds, sobel_y, padding=1, groups=preds.size(1))
        g_t_x = F.conv2d(target, sobel_x, padding=1, groups=preds.size(1))
        g_t_y = F.conv2d(target, sobel_y, padding=1, groups=preds.size(1))

        return F.l1_loss(
            torch.abs(g_pred_x) + torch.abs(g_pred_y),
            torch.abs(g_t_x) + torch.abs(g_t_y),
        )


@register_metric("snr")
class SNR(BaseMetric):
    """Signal-to-Noise Ratio."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        noise = preds - target
        # ``x**2`` on a complex tensor is the complex square, not |x|^2, so the
        # powers came out complex and the ``< 1e-10`` guard below raised
        # ("lt_cpu" not implemented for 'ComplexFloat'). Power is |x|^2 in both
        # domains; for real input ``.abs().pow(2)`` is identical to ``x**2``.
        if torch.is_complex(preds) or torch.is_complex(target):
            signal_power = target.abs().pow(2).mean()
            noise_power = noise.abs().pow(2).mean()
        else:
            signal_power = torch.mean(target**2)
            noise_power = torch.mean(noise**2)
        if noise_power < 1e-10:
            return torch.tensor(100.0, device=preds.device)
        return 10 * torch.log10(signal_power / noise_power)


@register_metric("pearson")
class PearsonCorrelation(BaseMetric):
    """Pearson Correlation Coefficient."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        pred_flat = preds.flatten().float()
        target_flat = target.flatten().float()

        pred_mean = pred_flat.mean()
        target_mean = target_flat.mean()

        pred_centered = pred_flat - pred_mean
        target_centered = target_flat - target_mean

        numerator = (pred_centered * target_centered).sum()
        denominator = torch.sqrt((pred_centered**2).sum() * (target_centered**2).sum())

        if denominator < 1e-10:
            return torch.tensor(0.0, device=self.device)

        return numerator / denominator


@register_metric("cosine_similarity")
class CosineSimilarity(BaseMetric):
    """Cosine Similarity."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        pred_flat = preds.flatten().float()
        target_flat = target.flatten().float()

        numerator = (pred_flat * target_flat).sum()
        denominator = torch.norm(pred_flat) * torch.norm(target_flat)

        if denominator < 1e-10:
            return torch.tensor(0.0, device=self.device)

        return numerator / denominator
