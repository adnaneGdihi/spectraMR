r"""High-Frequency Error Norm (HFEN) Metric.

Applies a Laplacian of Gaussian (LoG) filter to both prediction and target
before computing the L1 norm.  This highlights edges and fine anatomical
detail, proving that high-frequency content (clinical edges, tumour margins,
microtrabecular bone) is geometrically preserved by the reconstruction.

.. math::

    \text{HFEN}_i = \frac{\| \text{LoG}(\hat{x}_i) - \text{LoG}(x_i) \|_1}
                         {\| \text{LoG}(x_i) \|_1}

per slice :math:`i`; the batch value is the mean over slices, so a slice's score does
not depend on its batch-mates. ``pred = c * target`` scores :math:`|c - 1|` and a zero
prediction 1.0. A slice whose target has no LoG energy (air: zeros or interpolation residue) is NaN
and drops out of the mean; a batch of only such slices is NaN.

Higher HFEN indicates worse edge preservation (lower is better).

Reference:
    Ravishankar & Bresler, "MR Image Reconstruction From Highly
    Undersampled k-Space Data by Dictionary Learning", *IEEE TMI* (2011).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.registry import register_metric
from spectramr.core.volume_layout import fold_depth_into_batch


def _log_kernel(size: int = 15, sigma: float = 1.5) -> Tensor:
    """Build a 2D Laplacian-of-Gaussian (LoG) kernel.

    Args:
        size: Kernel spatial extent (odd integer).
        sigma: Gaussian standard deviation.

    Returns:
        LoG kernel ``(1, 1, size, size)`` normalised to unit sum-of-squares.
    """
    ax = torch.arange(size, dtype=torch.float32) - size // 2
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx**2 + yy**2
    s2 = sigma**2

    # LoG formula:  (r² - 2σ²) / σ⁴ · exp(-r² / 2σ²)
    g = torch.exp(-r2 / (2.0 * s2))
    log = ((r2 - 2.0 * s2) / (s2**2)) * g

    # Zero-mean normalisation
    log = log - log.mean()

    # Unit energy normalisation
    log = log / (log.norm() + 1e-8)

    return log.unsqueeze(0).unsqueeze(0)  # (1, 1, size, size)


#: Mean ``|LoG|`` per pixel at or below which a slice is air; well under the faintest real slice (2e-6).
_NO_EDGES = 1e-8


@register_metric("hfen")
class HFENMetric:
    """High-Frequency Error Norm.

    Measures fidelity of high-frequency (edge) content between prediction
    and ground truth, complementing PSNR/SSIM which are dominated by
    low-frequency structure.

    Example::

        from spectramr.core.metrics import compute_metric
        score = compute_metric("hfen", pred, target)  # lower is better
    """

    def __init__(
        self,
        kernel_size: int = 15,
        sigma: float = 1.5,
        **kwargs: Any,  # absorb unknown kwargs (e.g. device= from InfrastructureBuilder)
    ) -> None:
        """Initialise HFEN.

        Args:
            kernel_size: LoG kernel spatial extent.
            sigma: LoG Gaussian σ.
        """
        self._kernel = _log_kernel(kernel_size, sigma)
        self._pad = kernel_size // 2
        self._reference_slot = f"hfen_reference:{kernel_size}:{sigma}"
        # A pageable host-to-device copy is a sync, so the kernel is uploaded once
        # per (device, dtype) rather than on every call.
        self._kernel_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}

    @property
    def name(self) -> str:
        """Metric canonical name."""
        return "hfen"

    higher_is_better = False

    def _apply_log(self, x: Tensor) -> Tensor:
        """Apply the 2-D LoG filter to ``(B, C, H, W)`` or a depth-last ``(B, C, H, W, D)`` volume.

        A volume is filtered slice by slice along ``D``. Rank-3 ``(C, H, W)`` and rank-2
        ``(H, W)`` inputs are promoted with leading singleton batch dims.
        """
        key = (x.device, x.dtype)
        kernel = self._kernel_cache.get(key)
        if kernel is None:
            kernel = self._kernel.to(device=x.device, dtype=x.dtype)
            self._kernel_cache[key] = kernel

        # Promote rank to at least 4D.
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)  # (H, W) -> (1, 1, H, W)
        elif x.dim() == 3:
            x = x.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)

        if x.dim() == 4:
            B, C, H, W = x.shape
            x_flat = x.reshape(B * C, 1, H, W)
            filtered = F.conv2d(x_flat, kernel, padding=self._pad)
            return filtered.reshape(B, C, H, W)

        if x.dim() == 5:
            # Depth-last volume: filter each (H, W) slice, return the same layout.
            (folded,), depth = fold_depth_into_batch(x)
            n, C, H, W = folded.shape
            filtered = F.conv2d(folded.reshape(n * C, 1, H, W), kernel, padding=self._pad)
            filtered = filtered.reshape(n, C, H, W)
            if depth == 1:
                return filtered.reshape(x.shape)
            return filtered.reshape(n // depth, depth, C, H, W).permute(0, 2, 3, 4, 1)

        raise ValueError(
            f"[HFEN] Unsupported input rank {x.dim()} (shape={tuple(x.shape)}). "
            "Expected 2D/3D/4D/5D tensor; a 2D LoG kernel cannot be applied "
            "to higher-rank tensors without an explicit reduction policy."
        )

    @torch.no_grad()  # type: ignore[misc]
    def __call__(
        self,
        prediction: Tensor,
        target: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        """Compute HFEN.

        Args:
            prediction: Model output ``(B, C, H, W)``.
            target: Ground truth ``(B, C, H, W)``.

        Returns:
            0-d tensor on the input's device (lower = better): the mean of the
            per-slice ratios, NaN when no slice is defined. It stays on the device
            so the metrics computer's fused host transfer is the only sync.
        """
        # Handle complex inputs → magnitude
        if torch.is_complex(prediction):
            prediction = prediction.abs()

        def reference() -> Tensor:
            magnitude = target.abs() if torch.is_complex(target) else target
            return self._slices(self._apply_log(magnitude))

        pred_log = self._slices(self._apply_log(prediction))
        # The zero-filled baseline and the prediction are graded against one reference.
        tgt_log = memo(self._reference_slot, reference, target)

        numerator = (pred_log - tgt_log).abs().sum(dim=1)
        denom = tgt_log.abs().sum(dim=1)
        # A slice whose target has no LoG energy has no edges to preserve: NaN, not a huge ratio.
        per_slice = torch.where(
            denom > _NO_EDGES * tgt_log.shape[1], numerator / denom, float("nan")
        )
        return torch.nanmean(per_slice)

    @staticmethod
    def _slices(filtered: Tensor) -> Tensor:
        """``[N, K]``: one row per 2-D slice (depth-last volumes split along ``D``)."""
        if filtered.dim() == 5:
            filtered = filtered.permute(0, 4, 1, 2, 3).flatten(0, 1)
        return filtered.flatten(1)


__all__ = ["HFENMetric"]
