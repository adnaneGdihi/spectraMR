"""ROI-robust PSNR."""

from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.sample_aggregation import SAMPLE_AXIS_MIN_NDIM
from spectramr.core.types import Image, Tensor


@register_metric("robust_mri_psnr")
class RobustMRI_PSNR(BaseMetric):  # noqa: N801
    """Foreground-restricted PSNR for MRI — a **different quantity** from ``psnr``.

    An MRI slice is mostly black air. Whole-image PSNR therefore spends most of its
    average on background the model gets right for free, which flatters a
    reconstruction whose anatomy is poor. This metric restricts the error to the
    tissue support so the object dominates the score.

    **It is expected to disagree with** :class:`PSNR`, and the disagreement is the
    point — do not "reconcile" them. Measured on a phantom that is 76% background:
    noise injected *only* into the air region drops whole-image ``psnr`` to 18.2 dB
    while this metric stays at its perfect-match sentinel, because the anatomy was
    untouched. Under uniform noise it reads ~2 dB below ``psnr``, tissue-only error
    being the harder average. ``psnr`` is canonical; this is the one to monitor when
    the claim is about anatomical fidelity rather than whole-frame reproduction.

    Addresses three critical issues in MRI PSNR computation:
    1. Background Zero-Inflation: Only computes PSNR on tissue regions
    2. Data Range Hallucination: Uses robust target range (percentile) as data_range
    3. Magnitude Support: Handles complex-valued MRI data correctly

    This metric prevents artificially inflated PSNR scores caused by:
    - Thousands of "correct" zero-predictions in background air regions
    - Single-pixel outliers (DC spikes) that inflate the data range

    References:
        - Knoll et al. "Assessment of the generalization of learned image
          reconstruction" MRM 2019
    """

    def __init__(
        self,
        background_threshold: float = 1e-5,
        data_range_percentile: float = 0.999,
        device: str | torch.device = "cpu",
    ):
        """Initialize Robust MRI PSNR.

        Args:
            background_threshold: Threshold for tissue vs. background.
                Voxels with magnitude > threshold are considered tissue.
                Default 1e-5 works for normalized data [0, 1].
            data_range_percentile: Percentile for dynamic range estimation (0.0-1.0).
                Default 0.999 ignores top 0.1% outliers (like DC spikes).
            device: Device for computation.
        """
        super().__init__(device)
        self.background_threshold = background_threshold
        self.data_range_percentile = data_range_percentile
        self.to(self.device)

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        background_threshold: float | None = None,
        data_range_percentile: float | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute ROI-masked PSNR only within tissue support region.

        Args:
            preds: Predicted image (complex or real)
            target: Target image (complex or real)
            background_threshold: Override default threshold
            data_range_percentile: Override default percentile
            **kwargs: Additional arguments (ignored)

        Returns:
            PSNR value in dB computed only on tissue voxels
        """
        preds = preds.to(self.device)
        target = target.to(self.device)

        # 1. Compute magnitude for both pred and target
        if torch.is_complex(preds):
            pred_mag = torch.abs(preds)
        elif preds.dim() == 4 and preds.shape[1] == 2:
            # [B, 2, H, W] real/imag encoding
            pred_mag = torch.sqrt(preds[:, 0] ** 2 + preds[:, 1] ** 2)
        else:
            pred_mag = torch.abs(preds)

        if torch.is_complex(target):
            target_mag = torch.abs(target)
        elif target.dim() == 4 and target.shape[1] == 2:
            target_mag = torch.sqrt(target[:, 0] ** 2 + target[:, 1] ** 2)
        else:
            target_mag = torch.abs(target)

        # 2. Tissue mask from the target, PER SAMPLE: a batch-wide percentile and
        #    a pooled MSE made the score depend on which images shared a batch
        #    (sample_aggregation). The sample axis is read off the input, because
        #    the two-channel magnitude above has already dropped a dimension.
        n_samples = target.shape[0] if target.ndim >= SAMPLE_AXIS_MIN_NDIM else 1
        pred_mag = pred_mag.reshape(n_samples, -1)
        target_mag = target_mag.reshape(n_samples, -1)

        thresh = (
            background_threshold if background_threshold is not None else self.background_threshold
        )
        percentile = (
            data_range_percentile
            if data_range_percentile is not None
            else self.data_range_percentile
        )
        if percentile < 1.0:
            robust_max = torch.quantile(target_mag, percentile, dim=1)
        else:
            robust_max = target_mag.amax(dim=1)

        # Every branch is a device-side `torch.where` and the mask is applied by
        # masked sums, not boolean indexing (a nonzero() sync), so the metrics
        # computer's fused host transfer stays the only sync.
        cutoff = torch.where(robust_max > thresh, robust_max * 0.05, thresh)
        tissue_mask = target_mag > cutoff.unsqueeze(1)
        n_tissue = tissue_mask.sum(dim=1)
        no_tissue = n_tissue == 0

        # 3. MSE on the tissue support; `where`, not `* mask`, so a non-finite
        #    background voxel cannot leak NaN into the tissue average. A sample
        #    with no tissue falls back to its whole-image PSNR.
        sq_err = (pred_mag - target_mag) ** 2
        mse_tissue = torch.where(tissue_mask, sq_err, 0).sum(dim=1) / n_tissue.clamp_min(1)
        mse = torch.where(no_tissue, sq_err.mean(dim=1), mse_tissue)

        # 4. Data range: robust max of the target magnitude, which ignores DC
        #    spikes. The two branches guard a degenerate maximum differently.
        data_range = torch.where(
            no_tissue,
            torch.where(robust_max > 0, robust_max, 1.0),
            torch.where(robust_max < 1e-10, 1.0, robust_max),
        )

        # 5. No mse == 0 sentinel and no clamp -- see PSNR.compute_metric; the epsilon regularizes
        # the exact-match case.
        psnr = 20 * torch.log10(data_range.to(mse.dtype) / (torch.sqrt(mse) + 1e-10))
        return psnr.mean()
