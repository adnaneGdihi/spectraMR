"""Diagnostics of learned representations: retrieval and latent KL."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("logit_top1_accuracy", strategy_only=True)
class LogitTop1Accuracy(BaseMetric):
    """Share of rows of ``[B, N]`` logits ``preds`` whose largest is at the index ``target``."""

    higher_is_better = True
    REQUIRES_MATCHING_SHAPES = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return (preds.argmax(dim=1) == target).float().mean()


@register_metric("per_latent_gaussian_kl", strategy_only=True)
class PerLatentGaussianKL(BaseMetric):
    """KL(N(mu, exp(logvar)) || N(0, 1)) of each latent channel (dim 1), in float32.

    ``preds`` is ``mu`` and ``target`` is ``logvar``; every other dim is averaged.
    """

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        mu32, lv32 = preds.detach().float(), target.detach().float()
        kl = 0.5 * (mu32.square() + lv32.exp() - lv32 - 1.0)
        return kl.transpose(0, 1).flatten(1).mean(dim=1)
