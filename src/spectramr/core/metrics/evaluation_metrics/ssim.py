"""SSIM and its clinical variant."""

from typing import Any

import torch

from spectramr.core.metrics.data_range_contract import QuantileScaleContract
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.evaluation_metrics.image_data_range import resolve_image_data_range
from spectramr.core.metrics.evaluation_metrics.ssim_core import (
    _guard_ssim_codomain,
    compute_ssim_map,
    gaussian_kernel,
)
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor
from spectramr.core.volume_layout import fold_depth_into_batch


@register_metric("ssim")
class SSIMMetric(BaseMetric):
    """Structural Similarity Index (SSIM) Metric.

    .. math::

        SSIM(x, y) = \\frac{(2\\mu_x\\mu_y + C_1)(2\\sigma_{xy} + C_2)}{(\\mu_x^2 + \\mu_y^2 + C_1)(\\sigma_x^2 + \\sigma_y^2 + C_2)}

    Where:
    - :math:`\\mu_x, \\mu_y`: Local means
    - :math:`\\sigma_x^2, \\sigma_y^2`: Local variances
    - :math:`\\sigma_{xy}`: Local covariance
    - :math:`C_1, C_2`: Stabilization constants
    """

    def __init__(
        self,
        window_size: int = 11,
        data_range: float | None = None,  # None means auto-detect
        sigma: float = 1.5,
        device: str | torch.device = "cpu",
    ):
        super().__init__(device)
        self.window_size = window_size
        self.data_range = data_range  # None = auto-detect from data
        self.sigma = sigma
        self.register_buffer("window", gaussian_kernel(window_size, sigma, self.device))
        self.to(self.device)

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        window_size: int | None = None,
        data_range: float | None = None,
        scale_contract: QuantileScaleContract | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute SSIM; ``scale_contract`` as in :func:`resolve_image_data_range`."""
        assert preds.shape == target.shape
        # SSIM's luminance/contrast/structure terms are defined on a real
        # intensity field; there is no accepted complex form. Rather than
        # silently substitute ``.abs()`` -- which would grade a DIFFERENT
        # quantity than the caller passed, and hide a phase-carrying prediction
        # behind a magnitude score -- say so. (Before this the same call died
        # inside ``resolve_image_data_range`` with `"min_all" not implemented
        # for 'ComplexFloat'`, which names torch's kernel table, not the
        # caller's mistake.)
        if torch.is_complex(preds) or torch.is_complex(target):
            raise TypeError(
                "SSIM is undefined for complex tensors; it grades a real "
                "intensity field. Pass magnitudes explicitly "
                "(`preds.abs()`, `target.abs()`) if that is the comparison you "
                "want, or use a complex-aware metric (psnr with "
                "`domain='kspace'`, nmse, kspace_error)."
            )
        preds = preds.to(self.device)
        target = target.to(self.device)

        # Volumes are scored slice by slice, depth-last as collation delivers them.
        (preds, target), _ = fold_depth_into_batch(preds, target)

        ws = window_size if window_size is not None else self.window_size

        dr = resolve_image_data_range(
            target,
            data_range if data_range is not None else self.data_range,
            metric_name="ssim",
            contract=scale_contract,
        )

        # Recreate window if size changed
        if ws != self.window_size:
            window = gaussian_kernel(ws, self.sigma, self.device).to(preds.device)
        else:
            window = self.window.to(preds.device)

        channels = preds.size(1)
        if window.shape[0] != channels:
            window = window.expand(channels, 1, ws, ws)

        ssim_map = compute_ssim_map(
            preds, target, window, dr, share=f"ssim_moments:{ws}:{self.sigma}"
        )
        return _guard_ssim_codomain(ssim_map.mean(), metric_name="ssim")


@register_metric("clinical_ssim")
class ClinicalSSIM(SSIMMetric):
    """SSIM averaged over each slice's tissue support, then over slices.

    Every slice is scored on its own: the auto-mask is ``|target| > 0.05 * max|target|``
    of that slice, the masked mean is taken within the slice, and the batch value is the
    mean over slices with a non-empty mask. With ``slice_data_range`` (the ``[B]`` per-slice
    peak the physical-unit validation path passes) each slice also gets its own range.
    A slice's score therefore does not depend on its batch-mates, so a batch-2 validation
    and a batch-1 test pass agree. A batch where no slice has tissue is NaN.
    """

    #: Read by the metrics computer: it routes ``SLICE_DATA_RANGE_KWARG`` here.
    consumes_slice_data_range = True

    def compute_metric(  # type: ignore[override]
        self,
        preds: Image,
        target: Image,
        mask: Image | None = None,
        window_size: int | None = None,
        data_range: float | None = None,
        scale_contract: QuantileScaleContract | None = None,
        slice_data_range: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Per-slice masked SSIM, averaged over the slices that have a mask.

        Args:
            preds: Prediction ``[B, C, H, W]`` or a depth-last volume.
            target: Reference, same shape.
            mask: Optional support; ``None`` builds the per-slice auto-mask.
            window_size: Gaussian window size override.
            data_range: Scalar range; see :func:`resolve_image_data_range`.
            scale_contract: Declared percentile scale, see :func:`resolve_image_data_range`.
            slice_data_range: ``[B]`` per-sample range; wins over ``data_range``.

        Returns:
            0-d tensor, NaN when no slice has a non-empty mask.
        """
        # Volumes are scored slice by slice, depth-last as collation delivers them.
        (preds, target), depth = fold_depth_into_batch(preds, target)
        preds = preds.to(self.device)
        target = target.to(self.device)
        n = target.shape[0]
        if mask is None:
            peak = target.abs().reshape(n, -1).amax(dim=1).view(n, 1, 1, 1)
            mask = (target.abs() > 0.05 * peak).float()
        elif mask.ndim == 5:
            (mask,), _ = fold_depth_into_batch(mask)

        # Ensure mask is same shape
        if mask.shape != preds.shape:  # noqa: SIM102
            # Basic handling, assuming N, 1, H, W mask for N, C, H, W img
            if mask.shape[1] == 1 and preds.shape[1] > 1:
                mask = mask.repeat(1, preds.shape[1], 1, 1)

        mask = mask.to(self.device)

        ws = window_size if window_size is not None else self.window_size
        if slice_data_range is not None:
            dr = slice_data_range.to(device=self.device).reshape(-1)
            if depth > 1:
                dr = dr.repeat_interleave(depth)
            dr = dr.view(n, 1, 1, 1)
        else:
            # Mirror the parent SSIMMetric data_range auto-detect; a registry-built
            # clinical_ssim has self.data_range=None.
            dr = resolve_image_data_range(
                target,
                data_range if data_range is not None else self.data_range,
                metric_name="clinical_ssim",
                contract=scale_contract,
            )

        if ws != self.window_size:
            window = gaussian_kernel(ws, self.sigma, self.device).to(preds.device)
        else:
            window = self.window.to(preds.device)

        channels = preds.size(1)
        if window.shape[0] != channels:
            window = window.expand(channels, 1, ws, ws)

        ssim_map = compute_ssim_map(
            preds, target, window, dr, share=f"ssim_moments:{ws}:{self.sigma}"
        )

        weight = mask.reshape(n, -1)
        support = weight.sum(dim=1)
        per_slice = (ssim_map.reshape(n, -1) * weight).sum(dim=1) / support.clamp_min(1e-8)
        defined = support > 0
        n_defined = defined.sum()
        value = torch.where(defined, per_slice, 0.0).sum() / n_defined.clamp_min(1)
        # With no defined slice ``value`` is 0, which passes the guard; ``where`` then makes it NaN.
        value = _guard_ssim_codomain(value, metric_name="clinical_ssim")
        return torch.where(n_defined > 0, value, float("nan"))
