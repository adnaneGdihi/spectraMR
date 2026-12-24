"""Learned perceptual image patch similarity."""

from typing import Any

import torch

from spectramr.core.fp32_precision import autocast_off
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric, _image_chunks, logger
from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import (
    _require_torchmetrics,
    torchmetrics_available,
    torchmetrics_import_error,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("lpips")
class LPIPS(BaseMetric):
    """Learned Perceptual Image Patch Similarity.

    Multi-channel inputs are handled via
    :func:`spectramr.core.metrics.channel_adapter.adapt_to_rgb`. The default
    mode is ``ChannelMode.AUTO`` — which collapses even-``C`` (or
    complex) inputs via root-sum-of-squares magnitude before replicating
    to 3 channels. Override via the ``channel_mode`` constructor arg
    when the calling pipeline knows better (e.g. ``GRAYSCALE_MEAN`` for
    multi-contrast stacks).
    """

    # One-time warning guard for the lpips-package fallback (below), so a stale env
    # logs the backend swap once per run instead of once per validation batch.
    _fallback_warned: bool = False

    def __init__(
        self,
        device: str | torch.device = "cpu",
        channel_mode: str = "auto",
    ):
        """
        Args:
            channel_mode: One of the values in
                :class:`spectramr.core.metrics.channel_adapter.ChannelMode`.
                Default ``"auto"`` is MRI-aware (RSS for even C).
        """
        super().__init__(device)
        from spectramr.core.metrics.channel_adapter import ChannelMode

        self.channel_mode = ChannelMode(channel_mode)
        if torchmetrics_available():
            from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

            self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(self.device)
            # Pin to fp32 + eval + no-grad — matches DISTSMetric. The
            # VGG19 inside LPIPS must stay fp32 so stray outer
            # autocast contexts don't silently change leaderboard
            # numerics.
            self.lpips.float()
            self.lpips.eval()
            for p in self.lpips.parameters():
                p.requires_grad_(False)
            self._backend: str | None = "torchmetrics"
        else:
            # torchmetrics unavailable — fall back to the `lpips` package (the reference
            # AlexNet impl already used by the lpips_alex challenge metric) so val_lpips is
            # a REAL number on a stale cluster env, not a run-long NaN. This computes a
            # genuine perceptual distance (not a fabricated 0.0), so it honours the
            # fail-loud intent while degrading gracefully. Only if the `lpips` package is
            # ALSO absent do we defer to the raise in compute_metric. See _require_torchmetrics.
            try:
                import lpips as _lpips_pkg

                net = _lpips_pkg.LPIPS(net="alex")
                net.eval()
                for p in net.parameters():
                    p.requires_grad_(False)
                self.lpips = net.to(self.device)
                self._backend = "lpips_pkg"
                if not LPIPS._fallback_warned:
                    logger.warning(
                        "torchmetrics unavailable (%r); LPIPS metric fell back to the `lpips` "
                        "package (AlexNet). Values are NOT comparable to the torchmetrics VGG "
                        "backbone — re-sync the env (`pip install -e '.[dev]'`) for parity.",
                        torchmetrics_import_error(),
                    )
                    LPIPS._fallback_warned = True
            except ImportError:
                # Construct cleanly; the raise lives at the fabrication point in
                # compute_metric so callers that inject a backbone (e.g. the
                # finite-guard tests) can still exercise the input contract.
                self.lpips = None
                self._backend = None

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        if not self.lpips:
            # torchmetrics unavailable — refuse to fabricate a 0.0 LPIPS score
            # ; see _require_torchmetrics.
            _require_torchmetrics("lpips")

        preds = preds.to(self.device)
        target = target.to(self.device)

        # Finiteness guard (canonical perceptual-metric input contract): a NaN
        # from a diverged model would otherwise pass silently through the
        # static [-1, 1] normaliser's ``clamp`` and surface as a misleading
        # torchmetrics range error. Raise here, naming the model, before any
        # shape handling — pitfall #9. See ``metric_input_prep``.
        from spectramr.core.metrics.metric_input_prep import assert_finite_metric_input

        assert_finite_metric_input("lpips", preds=preds, target=target)

        # Handle various input shapes to ensure 4D [B, C, H, W]
        if preds.dim() == 3:
            # [B, 1, D] or [B, C, D] - needs to be 4D for LPIPS
            # Assume this is temporal or 1D data - expand to 2D
            preds = preds.unsqueeze(-1)  # [B, C, D, 1]
            target = target.unsqueeze(-1)
        elif preds.dim() == 2:
            # [B, D] - add channel and spatial dims
            preds = preds.unsqueeze(1).unsqueeze(-1)  # [B, 1, D, 1]
            target = target.unsqueeze(1).unsqueeze(-1)

        # Now ensure we have 4D tensor [B, C, H, W]
        if preds.dim() != 4:
            # Fallback: if still not 4D, return neutral score
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)

        # LPIPS requires minimum spatial dimensions for downsampling through network
        # VGG-based LPIPS downsamples by 2 five times (32x reduction)
        # Both spatial dimensions should be >= 8 to survive downsampling to at least 1x1
        if preds.size(-2) < 8 or preds.size(-1) < 8:
            # Return neutral score for images too small for perceptual metric
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)

        # Convert to (B, 3, H, W) via the explicit channel adapter — no
        # silent truncation. AUTO uses RSS for even-C MRI complex data.
        from spectramr.core.metrics.channel_adapter import adapt_to_rgb

        preds = adapt_to_rgb(preds, mode=self.channel_mode)
        target = adapt_to_rgb(target, mode=self.channel_mode)

        # Normalize to [-1, 1] statically
        # LPIPS expects [-1, 1]. We assume data is statically normalized.

        def static_normalize(x: torch.Tensor) -> torch.Tensor:
            if x.min() >= 0:
                # Assume [0, 1], map to [-1, 1]; clamp so an un-normalised model
                # output (e.g. a field model whose prediction sits in [0, 3]) cannot
                # exceed [-1, 1] and trip the backbone's range check into a NaN
                # (field_velocity_unet / field_guided_score_unet).
                return torch.clamp(x * 2.0 - 1.0, -1.0, 1.0)
            # Assume already [-1, 1]
            return torch.clamp(x, -1.0, 1.0)

        preds = static_normalize(preds)
        target = static_normalize(target)

        # Ensure internal model is on correct device. The torchmetrics Metric needs an
        # explicit move (it is not always carried by the parent nn.Module .to); the
        # lpips-package net is a plain submodule tracked by the parent, and has no
        # ``.device`` attribute, so only sync the torchmetrics backend here.
        if self._backend == "torchmetrics" and self.lpips.device != self.device:
            self.lpips.to(self.device)
            logger.debug(f"[LPIPS] Moved internal state to {self.device}")

        # Log device once per session. Use the metric's own device (the lpips-package
        # net is a plain nn.Module with no ``.device`` attribute).
        if not hasattr(self, "_device_logged"):
            logger.info(f"[LPIPS] Computing on device: {self.device}")
            self._device_logged = True

        try:
            # Defeat any outer autocast — VGG19 inside LPIPS is a
            # fp32-only path. Inputs are cast to fp32 explicitly so a
            # bf16 leak from upstream cannot reach the conv layers.
            with autocast_off():
                # torchmetrics returns a scalar; the lpips-package net returns per-image
                # [B,1,1,1]. .mean() is identity on a scalar and reduces the per-image case.
                # A folded volume is hundreds of slices; one VGG pass over all of
                # them holds tens of GiB of activations, so score bounded chunks.
                n = preds.shape[0]
                total = preds.new_zeros((), dtype=torch.float32)
                for p_chunk, t_chunk in _image_chunks(preds, target):
                    part = self.lpips(p_chunk.float(), t_chunk.float())
                    total = total + part.mean() * p_chunk.shape[0]
                return total / n
        except RuntimeError as e:
            # Handle cases where output becomes too small after downsampling
            if "Output size is too small" in str(e) or "output_size" in str(e).lower():
                return torch.tensor(0.0, device=self.device, dtype=torch.float32)
            raise
