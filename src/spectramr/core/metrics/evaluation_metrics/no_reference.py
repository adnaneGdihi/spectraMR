"""No-reference image-quality metrics."""

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.config.schemas.enums import Regime
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.quantile import robust_quantile
from spectramr.core.types import Image, Mask, Tensor


@register_metric("gradient_entropy", requires_reference=False)
class GradientEntropy(BaseMetric):
    """Gradient Entropy."""

    def compute_metric(self, preds: Image, target: Image, bins: int = 256, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)

        # Robust channel handling: if too many channels, average to avoid blowup
        if preds.size(1) > 8:
            preds = preds.mean(dim=1, keepdim=True)
            target = target.mean(dim=1, keepdim=True)

        channels = preds.size(1)
        if channels > 1:
            sobel_x = sobel_x.repeat(channels, 1, 1, 1)
            sobel_y = sobel_y.repeat(channels, 1, 1, 1)

        grad_x = F.conv2d(preds, sobel_x, padding=1, groups=channels)
        grad_y = F.conv2d(preds, sobel_y, padding=1, groups=channels)

        magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)
        magnitude_norm = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-6)

        hist = torch.histc(magnitude_norm.view(-1), bins=bins, min=0, max=1)
        p = hist / (hist.sum() + 1e-6)
        p = p[p > 0]

        return -torch.sum(p * torch.log2(p + 1e-6))


@register_metric(
    "normalized_gradient_squared",
    requires_reference=False,
)
class NormalizedGradientSquared(BaseMetric):
    """Normalized gradient-squared focus measure (no-reference).

    The lower-cost autofocus counterpart to :class:`GradientEntropy` (McGee et
    al., *JMRI* 2000): the gradient energy normalized by the image energy,

    .. math::

        \\mathrm{NGS} = \\frac{\\sum_i (\\partial_x I)^2 + (\\partial_y I)^2}
                              {\\sum_i I^2 + \\epsilon}.

    The normalization makes it invariant to intensity scaling, so it compares
    sharpness across images of differing brightness. Higher = sharper; motion
    blur / smoothing lowers it. ``target`` is ignored (no-reference).
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        if preds.is_complex():
            preds = preds.abs()
        preds = preds.float()
        if preds.size(1) > 1:
            preds = preds.mean(dim=1, keepdim=True)

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=preds.dtype, device=preds.device
        ).view(1, 1, 3, 3)

        grad_x = F.conv2d(preds, sobel_x, padding=1)
        grad_y = F.conv2d(preds, sobel_y, padding=1)
        gradient_energy = (grad_x**2 + grad_y**2).sum()
        image_energy = (preds**2).sum() + 1e-8
        return gradient_energy / image_energy


@register_metric("efc", requires_reference=False)
class EFC(BaseMetric):
    """Entropy Focus Criterion."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)

        if preds.is_complex():  # noqa: SIM108
            energy = preds.real**2 + preds.imag**2
        else:
            energy = preds**2

        total_energy = energy.sum() + 1e-10
        p = energy / total_energy
        p_masked = p[p > 0]
        entropy = -torch.sum(p_masked * torch.log(p_masked))

        max_entropy = torch.log(torch.tensor(p.numel(), dtype=p.dtype, device=p.device))
        if max_entropy == 0:
            return torch.zeros_like(entropy)

        return entropy / max_entropy


@register_metric("fber", requires_reference=False)
class FBER(BaseMetric):
    """Foreground-Background Energy Ratio."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        mag = torch.abs(preds)

        # Otsu threshold approximation
        x = mag.flatten()
        min_val, max_val = x.min(), x.max()
        if min_val == max_val:
            return torch.tensor(1.0, device=self.device)

        hist = torch.histc(x, bins=256, min=min_val, max=max_val)
        p = hist / x.numel()
        omega = torch.cumsum(p, dim=0)
        mu = torch.cumsum(p * torch.arange(256, device=x.device), dim=0)
        mu_t = mu[-1]
        sigma_b_squared = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-6)
        threshold = min_val + (torch.argmax(sigma_b_squared).float() / 256) * (max_val - min_val)

        bg_mask = mag < threshold
        fg_mask = mag >= threshold

        if bg_mask.sum() == 0 or fg_mask.sum() == 0:
            return torch.tensor(1.0, device=self.device)

        bg_energy = (mag[bg_mask] ** 2).mean()
        fg_energy = (mag[fg_mask] ** 2).mean()

        if bg_energy == 0:
            return torch.tensor(100.0, device=self.device)

        return fg_energy / bg_energy


@register_metric("cnr")
class CNR(BaseMetric):
    """Contrast-to-Noise Ratio."""

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        mask1: Mask | None = None,
        mask2: Mask | None = None,
        **kwargs: Any,
    ) -> Tensor:
        preds = preds.to(self.device)

        # Heuristic segmentation if masks not provided
        if mask1 is None:
            # Very simple background/signal split
            thresh = 0.1 * preds.max()
            mask1 = preds < thresh  # BG
            mask2 = preds >= thresh  # Signal

        if mask2 is None:
            raise ValueError("mask2 is required when mask1 is given")
        if mask1.sum() == 0 or mask2.sum() == 0:
            return torch.tensor(0.0, device=self.device)

        mu1 = preds[mask1].mean()
        mu2 = preds[mask2].mean()
        sigma1 = preds[mask1].std()

        if sigma1 < 1e-6:
            sigma1 = 1.0

        return torch.abs(mu1 - mu2) / sigma1


@register_metric("cjv", workflows=frozenset({Regime.STRUCTURAL}))
class CJV(BaseMetric):
    """Coefficient of Joint Variation between white and grey matter.

    ``(sigma_wm + sigma_gm) / |mu_wm - mu_gm|``. Lower is better: it drops when
    the two tissue classes stay tight and well separated, and rises with noise or
    INU. Tissue classes are approximated by intensity percentile rather than a
    real segmentation.

    Tagged ``mri_structural`` — and only that. CJV presupposes anatomical
    grey/white contrast, so it is meaningless on a parameter map, a velocity
    field or an ADC map.

    Returns ``NaN`` (skip) when the image admits no two-class separation, rather
    than a number. See :meth:`compute_metric`.
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Coefficient of joint variation, or ``NaN`` if it is not measurable.

        The degenerate branches return ``NaN`` rather than a sentinel, matching
        ``b0_field_rmse``/``adc_mae``. They previously returned ``1.0`` (no
        separable tissue classes) and ``10.0`` (coincident class means), which
        are both perfectly ordinary CJV readings — so the one image that most
        needs flagging, a collapsed or uniform prediction with no tissue
        contrast at all, scored a healthy ``1.0`` and looked fine (pitfall #9).
        ``NaN`` propagates to the reporting layer as "not computed", which is the
        truth.
        """
        preds = preds.to(self.device)
        nan = torch.tensor(float("nan"), device=self.device)
        # Heuristic segmentation for WM/GM
        flat = preds.reshape(-1)
        thresh = robust_quantile(flat, 0.99)
        wm_mask = preds >= 0.6 * thresh
        gm_mask = (preds >= 0.2 * thresh) & (preds < 0.6 * thresh)

        # .std() of a single element is NaN, so both classes need >= 2 voxels.
        if wm_mask.sum() < 2 or gm_mask.sum() < 2:
            return nan

        mu_wm = preds[wm_mask].mean()
        mu_gm = preds[gm_mask].mean()
        sigma_wm = preds[wm_mask].std()
        sigma_gm = preds[gm_mask].std()

        denom = torch.abs(mu_wm - mu_gm)
        if denom < 1e-6:
            return nan

        return (sigma_wm + sigma_gm) / denom


@register_metric("nr_iqa", requires_reference=False)
class NRIQA(BaseMetric):
    """No-Reference Image Quality Assessment."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        # Simple sharpness/contrast measure
        gray = preds.mean(dim=1, keepdim=True)
        grad_x = gray[:, :, :, 1:] - gray[:, :, :, :-1]
        grad_y = gray[:, :, 1:, :] - gray[:, :, :-1, :]
        sharpness = grad_x.abs().mean() + grad_y.abs().mean()
        return sharpness
