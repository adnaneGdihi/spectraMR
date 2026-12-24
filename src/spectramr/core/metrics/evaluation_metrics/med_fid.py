"""Frechet distance on InceptionV3 features."""

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric, _image_chunks
from spectramr.core.metrics.evaluation_metrics.torchvision_backbone import (
    Inception_V3_Weights,
    inception_v3,
    torchvision,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("med_fid")
class MedFID(BaseMetric):
    """Frechet distance on ImageNet InceptionV3 features (RadImageNet weights are not used).

    Raises RuntimeError at update/compute when the Inception weights cannot be
    loaded; it never substitutes another feature extractor.
    """

    def __init__(
        self,
        feature_dim: int = 2048,
        device: str | torch.device = "cpu",
    ):
        super().__init__(device)
        self.feature_dim = feature_dim
        self.summarize = True  # Summary-based

        # Accumulate features for batch computation
        self.pred_features: list[torch.Tensor] = []
        self.target_features: list[torch.Tensor] = []

        # Try to load feature extractor
        self._setup_extractor()

    def _setup_extractor(self) -> None:
        """Load InceptionV3; on failure remember the cause and refuse at use."""
        self._extractor_error: BaseException | None = None
        if torchvision is not None:
            try:
                self.model = inception_v3(
                    weights=Inception_V3_Weights.DEFAULT,
                    transform_input=False,
                )
                self.model.fc = nn.Identity()  # Remove classification head
                self.model.eval()
                self.model.to(self.device)
                self._model_available = True
            except (OSError, RuntimeError, ValueError) as exc:
                self._model_available = False
                self._extractor_error = exc
        else:
            self._model_available = False
            self._extractor_error = ImportError("torchvision is not installed")

    def _require_extractor(self) -> None:
        if not self._model_available:
            raise RuntimeError(
                "med_fid needs the InceptionV3 weights, which could not be loaded "
                f"(cause: {self._extractor_error!r}). Refusing to report a distance on "
                "pooled pixels; provide the cached weights or remove 'med_fid' from the metrics."
            )

    def extract_features(self, img: torch.Tensor) -> torch.Tensor:
        """Extract features from image."""
        self._require_extractor()

        features = []
        with torch.no_grad():
            for (chunk,) in _image_chunks(img):
                chunk = F.interpolate(chunk, size=(299, 299), mode="bilinear", align_corners=False)
                if chunk.shape[1] == 1:
                    chunk = chunk.repeat(1, 3, 1, 1)
                features.append(self.model(chunk))

        return torch.cat(features, dim=0)

    def update(self, preds: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> None:
        """Accumulate features for FID computation."""
        """Accumulate features for FID computation."""
        pred_feat = self.extract_features(preds.to(self.device))
        target_feat = self.extract_features(target.to(self.device))

        self.pred_features.append(pred_feat)
        self.target_features.append(target_feat)

    def compute(self) -> torch.Tensor:
        """Compute FID from accumulated features."""
        self._require_extractor()
        if len(self.pred_features) == 0:
            return torch.tensor(float("inf"), device=self.device)

        pred_feat = torch.cat(self.pred_features, dim=0)
        target_feat = torch.cat(self.target_features, dim=0)
        # One image has no covariance: torch.cov returns NaN and sqrtm then stalls on it.
        if min(pred_feat.shape[0], target_feat.shape[0]) < 2:
            raise ValueError(
                "med_fid needs at least two images per set to estimate a covariance; got "
                f"{pred_feat.shape[0]} predicted and {target_feat.shape[0]} target."
            )

        # Compute statistics
        mu1, sigma1 = pred_feat.mean(dim=0), torch.cov(pred_feat.T)
        mu2, sigma2 = target_feat.mean(dim=0), torch.cov(target_feat.T)

        # Convert to numpy for stable sqrtm computation
        mu1_np = mu1.cpu().numpy()
        mu2_np = mu2.cpu().numpy()
        sigma1_np = sigma1.cpu().numpy()
        sigma2_np = sigma2.cpu().numpy()

        diff_np = mu1_np - mu2_np
        fid_np = diff_np.dot(diff_np)

        # Full FID needs sqrtm of product
        import scipy.linalg as linalg

        eps = 1e-6
        covmean = linalg.sqrtm(sigma1_np.dot(sigma2_np))  # SciPy >= 1.18 removed ``disp``

        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1_np.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1_np + offset).dot(sigma2_np + offset))

        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid_np = fid_np + np.trace(sigma1_np) + np.trace(sigma2_np) - 2 * np.trace(covmean)

        return torch.tensor(fid_np, device=self.device, dtype=torch.float32)

    def reset(self) -> None:
        """Reset accumulated features."""
        self.pred_features = []
        self.target_features = []

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Single-batch FID approximation."""
        self.reset()
        self.update(preds, target)
        return self.compute()
