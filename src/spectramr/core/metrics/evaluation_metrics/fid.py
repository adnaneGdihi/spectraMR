"""Frechet Inception Distance backed by torchmetrics."""

from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric, _image_chunks, logger
from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import (
    _require_torchmetrics,
    torchmetrics_available,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("fid")
class FID(BaseMetric):
    """Frechet Inception Distance (FID) Metric.

    Multi-channel inputs are routed through
    :func:`spectramr.core.metrics.channel_adapter.adapt_to_rgb` before being
    fed to InceptionV3, which expects 3-channel RGB. See ``LPIPS`` for
    the same pattern.
    """

    def __init__(
        self,
        feature_layer: int = 2048,
        device: str | torch.device = "cpu",
        channel_mode: str = "auto",
    ):
        """
        Args:
            channel_mode: See :class:`spectramr.core.metrics.channel_adapter.ChannelMode`.
        """
        super().__init__(device)
        from spectramr.core.metrics.channel_adapter import ChannelMode

        self.channel_mode = ChannelMode(channel_mode)
        self.feature_layer = feature_layer
        self.summarize = True  # Compute once at the end

        self.use_torchmetrics = torchmetrics_available()
        if self.use_torchmetrics:
            from torchmetrics.image.fid import FrechetInceptionDistance

            from spectramr.core.parallel_groups import dp_group

            # torchmetrics syncs its feature state over the group given here; the data-
            # parallel group, so model-parallel peers are not counted twice.
            self.fid = FrechetInceptionDistance(
                feature=feature_layer, normalize=True, process_group=dp_group()
            ).to(self.device)
        else:
            logger.warning("FID unavailable: torchmetrics could not be imported")
            self.fid = None

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Compute FID."""
        if self.use_torchmetrics and self.fid:
            # Note: We do NOT reset here to allow accumulation if the object persists.
            # However, ValidationMetricsComputer currently recreates the object.
            # We will fix the recreation issue in strategy or computer.

            preds = preds.to(self.device)
            target = target.to(self.device)

            # Finiteness guard (canonical perceptual-metric input contract):
            # FID accumulates features across batches, so a single NaN-bearing
            # batch would silently corrupt the whole score. Raise here, naming
            # the model, before any feature update — pitfall #9. See
            # ``metric_input_prep`` (shared with LPIPS).
            from spectramr.core.metrics.metric_input_prep import (
                assert_finite_metric_input,
            )

            assert_finite_metric_input("fid", preds=preds, target=target)

            # Ensure internal model is on correct device
            if self.fid.device != self.device:
                self.fid.to(self.device)
                logger.debug(f"[FID] Moved internal state to {self.device}")

            # Adapt to (B, 3, H, W) — handles 1, 3, even-C MRI complex,
            # raises on ambiguous odd C != 1, 3.
            from spectramr.core.metrics.channel_adapter import adapt_to_rgb

            preds = adapt_to_rgb(preds, mode=self.channel_mode)
            target = adapt_to_rgb(target, mode=self.channel_mode)

            # Log device once per session
            if not hasattr(self, "_device_logged"):
                logger.info(f"[FID] Computing on device: {self.fid.device}")
                self._device_logged = True

            return self.update(preds, target, **kwargs)

        _require_torchmetrics("fid")

    def update(self, preds: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> Any:
        """Accumulate features for FID."""
        if not self.use_torchmetrics or not self.fid:
            return None  # nothing accumulates; compute() raises

        preds = preds.to(self.device)
        target = target.to(self.device)

        # Channel-adapter handles 1, 3, complex, and even-C multi-coil
        # — replaces silent grayscale-only fallback.
        from spectramr.core.metrics.channel_adapter import adapt_to_rgb

        preds = adapt_to_rgb(preds, mode=self.channel_mode)
        target = adapt_to_rgb(target, mode=self.channel_mode)

        # Update both real and fake feature stacks
        for t_chunk, p_chunk in _image_chunks(target, preds):
            self.fid.update(t_chunk.clamp(0, 1), real=True)
            self.fid.update(p_chunk.clamp(0, 1), real=False)

        return torch.tensor(0.0, device=self.device)

    def compute(self) -> torch.Tensor:
        """Finalize and compute FID."""
        if self.use_torchmetrics and self.fid:
            return self.fid.compute()
        _require_torchmetrics("fid")
