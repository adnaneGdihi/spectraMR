"""Peak signal-to-noise ratio."""

from typing import Any

import torch

from spectramr.core.metrics.data_range_contract import QuantileScaleContract
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.evaluation_metrics.image_data_range import resolve_image_data_range
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.sample_aggregation import per_sample_flat, per_sample_peak
from spectramr.core.types import Image, Tensor


@register_metric("psnr")
class PSNR(BaseMetric):
    """Peak Signal-to-Noise Ratio (PSNR) Metric — **the canonical PSNR**.

    Graded over the whole image. When a result says "PSNR" with no qualifier, it
    means this. :class:`RobustMRI_PSNR` is a *different quantity*, not a competing
    implementation of this one — see its docstring before trying to reconcile the
    two, because they are supposed to disagree.

    Supports both image-space and k-space domains with domain-aware data range.
    For k-space, uses physics-aware normalization to avoid negative PSNR values.

    .. math::

        PSNR = 20 \\cdot \\log_{10}\\left(\frac{MAX_I}{\\sqrt{MSE}}\right)

    Where:
    - :math:`MAX_I` is the maximum possible pixel value of the image.
    - :math:`MSE` is the Mean Squared Error.
    """

    def __init__(
        self,
        data_range: float | None = None,
        domain: str = "image",
        device: str | torch.device = "cpu",
        use_target_max: bool = False,
    ):
        """Initialize PSNR metric.

        Args:
            data_range: Fixed data range for PSNR. If None, auto-detects from target.
            domain: "image" (default) or "kspace". Affects default data_range handling.
            device: Device for computation.
            use_target_max: If True, uses target.max() as data_range instead of
                max-min. This prevents data_range hallucination when targets have
                varying dynamic ranges. Default False for backward compatibility.
        """
        super().__init__(device)
        self.data_range = data_range
        self.domain = domain
        self.use_target_max = use_target_max
        self.to(self.device)

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        data_range: float | None = None,
        domain: str | None = None,
        scale_contract: QuantileScaleContract | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute PSNR.

        Args:
            preds: Predicted image/k-space
            target: Target image/k-space
            data_range: Override data range for this computation
            domain: Override domain for this computation
            scale_contract: Declared percentile scale, see
                :func:`resolve_image_data_range`. Image domain only.
            **kwargs: Additional arguments (ignored)

        Returns:
            PSNR value in dB (unbounded; see the note below the computation)
        """
        assert preds.shape == target.shape, "Predictions and target must have same shape"

        preds = preds.to(self.device)
        target = target.to(self.device)

        # Determine data range with domain awareness
        declared = data_range if data_range is not None else self.data_range
        current_domain = domain or self.domain

        # PSNR is graded PER SAMPLE and then averaged. ``log`` is
        # concave, so a batch-level MSE reduced once and logged once is not the
        # mean of the per-sample scores -- it makes the published number a
        # function of how the loader happened to group the images (14.3 dB across
        # batch_size 1 -> 24 on a heterogeneous set). See
        # :mod:`spectramr.core.metrics.sample_aggregation` for the axis rule; a
        # tensor with no sample axis is one sample, which is the old formula.
        preds_flat = per_sample_flat(preds)
        target_flat = per_sample_flat(target)

        if declared is not None:
            dr = declared
        elif current_domain.lower() == "kspace":
            # k-space has no [0,1]/[-1,1] contract to verify against -- its scale
            # IS the acquisition's. Use the target's peak magnitude, floored so a
            # near-empty spectrum cannot divide PSNR into nonsense.
            #
            # Per sample, not per batch: the peak of the loudest spectrum in the
            # batch would otherwise set the reference for every other one, which
            # is the same batch-composition dependence the reduction above fixes.
            dr = per_sample_peak(target_flat, floor=0.01, empty_fallback=1.0)
        elif self.use_target_max:
            # Opt-in per-image range. Kept for callers that grade one image at a
            # time and accept the cross-image incomparability it buys -- so it is
            # resolved per image here too, which is what "per-image range" says.
            dr = per_sample_peak(target_flat, floor=0.0, empty_fallback=1.0)
        else:
            # Deliberately NOT per sample. This path resolves a *contract*
            # ([0, 1] vs [-1, 1]) from the sign of the data, not an extent, and a
            # per-sample sign test would read an all-positive sample of a [-1, 1]
            # dataset as [0, 1] and halve its range. Residual, stated rather than
            # hidden: on mixed-sign data the contract can still differ between two
            # batch compositions. ``metrics.data_range`` is the declared escape.
            dr = resolve_image_data_range(target, None, metric_name="psnr", contract=scale_contract)

        if torch.is_complex(preds) or torch.is_complex(target):
            # ``F.mse_loss`` has no complex kernel ("mse_cpu"/"mse_cuda" not
            # implemented for 'ComplexFloat'), so ``domain="kspace"`` -- the one
            # domain this metric resolves a data_range for from
            # ``torch.abs(target).max()`` -- crashed on the complex tensors it
            # exists to grade.
            #
            # E[|a-b|^2], NOT ``F.mse_loss(view_as_real(a), view_as_real(b))``:
            # the view_as_real form averages over 2x the elements and so returns
            # HALF the squared error, inflating PSNR by 10*log10(2) = 3.01 dB.
            # The magnitude-squared form is the physical energy of the residual
            # and matches what MSE/NMSE/NRMSE in this module already compute.
            mse = (preds_flat - target_flat).abs().pow(2).mean(dim=1)
        else:
            mse = (preds_flat - target_flat).pow(2).mean(dim=1)

        # No `if mse == 0: return 100.0` sentinel: a constant like that would rank an exact match
        # below an imperfect prediction once PSNR is unclamped. The `+ 1e-10` below already
        # regularizes mse == 0 to 20*log10(dr/1e-10) == 200 dB at dr=1 -- finite, above every
        # attainable imperfect score, and monotone in mse, which is all selection requires. Read it
        # as "indistinguishable from the reference at this precision", not as a measurement.
        # Dropping the branch also drops a GPU sync (`mse == 0` on a device scalar).

        if isinstance(dr, torch.Tensor):
            dr_tensor = dr.detach().clone().to(self.device)
        else:
            # A fill on the device: ``torch.tensor(dr, device=...)`` is a host copy and a sync.
            dr_tensor = mse.new_full((), dr)

        # Compute PSNR with numerical stability. ``mse`` is ``(N,)`` and ``dr`` is
        # either a scalar or ``(N,)``, so this is the per-sample score vector.
        psnr = 20 * torch.log10(dr_tensor / (torch.sqrt(mse) + 1e-10))

        # NOT clamped: a saturated metric is a destroyed one. Once every checkpoint scores the
        # bound, "best checkpoint" is decided by tie-break order and the arm has no model selection;
        # -47 dB and -112 dB are both terrible and are NOT the same terrible. The k-space case is
        # handled at the source: `domain="kspace"` resolves its own data_range from the target's
        # peak magnitude.
        #
        # Averaged over the sample axis LAST. With one sample, or a tensor with no sample axis, this
        # is a no-op.
        return psnr.mean()
