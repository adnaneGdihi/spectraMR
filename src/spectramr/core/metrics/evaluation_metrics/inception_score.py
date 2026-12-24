"""Inception Score."""

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric, _image_chunks, logger
from spectramr.core.metrics.evaluation_metrics.torchvision_backbone import (
    Inception_V3_Weights,
    inception_v3,
    torchvision,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("inception_score")
class InceptionScoreMetric(BaseMetric):
    """Inception Score (IS) Metric."""

    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__(device)
        self.generated_features: list[torch.Tensor] = []
        self.summarize = True  # Summary metric
        if torchvision is None:
            logger.warning("torchvision not found, IS will return 0.0")

        if torchvision:
            self.inception_model = inception_v3(
                weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False
            )
            self.inception_model.eval()
            self.inception_model.to(self.device)
        else:
            self.inception_model = None

    def forward(self, generated: Image, target: Image, **kwargs: Any) -> Any:  # type: ignore[override]
        """Standard IS forward."""
        return self.update(generated, target, **kwargs)

    def update(self, generated: Image, target: Image, **kwargs: Any) -> Any:  # type: ignore[override]
        """Accumulate features during loop."""
        if self.inception_model is None:
            return

        generated = generated.to(self.device)

        # Resize to 299x299
        if generated.shape[2] != 299 or generated.shape[3] != 299:
            generated = F.interpolate(
                generated, size=(299, 299), mode="bilinear", align_corners=False
            )

        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        generated = (generated - mean) / std

        with torch.no_grad():
            for (chunk,) in _image_chunks(generated):
                self.generated_features.append(F.softmax(self.inception_model(chunk), dim=1))

    def compute(self) -> float:
        # Every rank must reach the gather below, so the empty case cannot return early:
        # a rank that skipped it would leave its peers waiting in the collective.
        local = (
            torch.cat(self.generated_features, dim=0).detach().cpu()
            if self.generated_features
            else None
        )
        pieces = self._gather_probs_across_ranks(local)
        if not pieces:
            return 0.0

        all_probs = torch.cat(pieces, dim=0).to(self.device)
        p_y = torch.mean(all_probs, dim=0)
        kl_divs = []
        for probs in all_probs:
            kl_div = torch.sum(probs * (torch.log(probs + 1e-16) - torch.log(p_y + 1e-16)))
            kl_divs.append(kl_div)

        return float(torch.exp(torch.mean(torch.stack(kl_divs))).item())

    @staticmethod
    def _gather_probs_across_ranks(local: torch.Tensor | None) -> list[torch.Tensor]:
        """Every rank's class probabilities, so IS grades the whole validation set.

        torchmetrics' FID and KID synchronise their own state inside ``compute()``; this
        metric keeps a plain list, so each rank would otherwise report the IS of its own
        shard and ranks would disagree on the early-stopping and best-checkpoint decision.
        """
        import torch.distributed as dist

        from spectramr.core.parallel_groups import dp_group, dp_world_size

        if not (dist.is_available() and dist.is_initialized() and dp_world_size() > 1):
            return [] if local is None else [local]
        gathered: list[Any] = [None] * dp_world_size()
        dist.all_gather_object(gathered, local, group=dp_group())
        return [piece for piece in gathered if piece is not None]

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        # One-shot compute
        self.generated_features = []
        self.update(preds, target)
        return torch.tensor(self.compute(), device=self.device)
