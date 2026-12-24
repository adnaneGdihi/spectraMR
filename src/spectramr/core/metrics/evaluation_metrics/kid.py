"""Kernel Inception Distance."""

from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric, _image_chunks
from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import (
    _require_torchmetrics,
    torchmetrics_available,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("kid")
class KID(BaseMetric):
    """Wrapper for Kernel Inception Distance (stateful metric for batch accumulation).

    KID accumulates predictions and targets across multiple validation batches
    and only computes the final distance when finalize() is called.
    """

    # Mark as stateful/summary metric so ValidationMetricsComputer knows
    # to accumulate across batches rather than computing per-batch
    summarize = True

    def __init__(
        self,
        subset_size: int = 8,
        device: str | torch.device = "cpu",
        channel_mode: str = "auto",
    ):
        """
        Args:
            channel_mode: See :class:`spectramr.core.metrics.channel_adapter.ChannelMode`.
        """
        super().__init__(device)
        from spectramr.core.metrics.channel_adapter import ChannelMode

        # Re-assert summarize=True: BaseMetric.__init__ sets self.summarize=False as an
        # instance attribute, which would shadow this class's class-level True.
        self.summarize = True
        self.subset_size = subset_size
        self.channel_mode = ChannelMode(channel_mode)
        if torchmetrics_available():
            from torchmetrics.image.kid import KernelInceptionDistance

            self.kid = KernelInceptionDistance(subset_size=subset_size).to(self.device)
        else:
            # Construct cleanly (plumbing: subset_size / summarize) but refuse to
            # produce a score — the raise lives at the fabrication point in
            # compute(), not here, so per-batch accumulation stays a no-op.
            self.kid = None

    def update(
        self,
        preds: Image,
        target: Image,
        **kwargs: Any,
    ) -> None:
        """Accumulate predictions and targets for KID computation.

        Called once per validation batch. Data is accumulated internally
        until finalize() is called.
        """
        if self.kid:
            preds = preds.to(self.device)
            target = target.to(self.device)

            # Channel-adapter handles 1, 3, complex, and even-C multi-coil.
            from spectramr.core.metrics.channel_adapter import adapt_to_rgb

            preds = adapt_to_rgb(preds, mode=self.channel_mode)
            target = adapt_to_rgb(target, mode=self.channel_mode)

            if preds.dtype != torch.uint8:
                preds = (preds * 255).clamp(0, 255).byte()
            if target.dtype != torch.uint8:
                target = (target * 255).clamp(0, 255).byte()

            # Accumulate into internal state (DO NOT RESET)
            for t_chunk, p_chunk in _image_chunks(target, preds):
                self.kid.update(t_chunk, real=True)
                self.kid.update(p_chunk, real=False)

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Accumulate per-batch data. Actual computation happens in compute().

        This is called for each validation batch and just delegates to update().
        The final KID value is computed only once in finalize().

        Returns 0.0 during accumulation (real value comes from finalize()).
        """
        self.update(preds, target, **kwargs)
        return torch.tensor(0.0, device=self.device)

    def compute(self) -> Tensor:
        """Compute the final KID value after accumulating all batches.

        Should only be called once at the end of validation (by finalize()).
        """
        if self.kid:
            try:
                kid_value = self.kid.compute()
                # KernelInceptionDistance.compute() returns a tensor or tuple
                if isinstance(kid_value, (tuple, list)):
                    return kid_value[0]
                return kid_value
            except (ValueError, RuntimeError) as e:
                # Not enough samples or other error - return 0
                import logging

                logging.getLogger(__name__).warning(
                    f"Failed to compute KID (likely insufficient samples): {e}"
                )
                return torch.tensor(0.0, device=self.device)
        # self.kid is None → torchmetrics unavailable. Refuse to fabricate a 0.0
        # KID at finalize; see _require_torchmetrics.
        _require_torchmetrics("kid")
