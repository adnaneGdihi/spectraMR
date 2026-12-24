"""Pixelwise split-conformal half-widths and the coverage and width maps (SPEC-LIFECYCLE-001 U5).

Cost class: ``calibrate_half_width`` once per run on device (one sort-free ``kthvalue`` over the
calibration stack); ``coverage_and_width_maps`` once per test set, reduces over scans on device.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from spectramr.core.rank_select import kthvalue
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.conformal import ConformalCalibrator

#: ``absolute_residual``: one radius for every pixel; ``pixelwise``: a quantile per pixel or block.
PIXELWISE_SCORES: tuple[str, ...] = ("absolute_residual", "pixelwise")


@dataclass(frozen=True)
class ConformalMaps:
    """Per-pixel empirical coverage and mean interval width over the test half."""

    coverage: Tensor  # [H, W], fraction of scans whose reference fell inside the interval
    width: Tensor  # [H, W], mean full interval width (2 x half-width)
    width_is_constant_by_construction: bool


def _check_score(score: str) -> None:
    if score not in PIXELWISE_SCORES:
        raise ConfigurationError(
            f"unknown conformal map score {score!r}; one of {PIXELWISE_SCORES}"
        )


def calibrate_half_width(
    prediction: Tensor, reference: Tensor, alpha: float, *, score: str, block: int = 1
) -> Tensor:
    """Half-width map ``[H, W]`` from ``[N, H, W]`` calibration stacks (finite-sample split conformal).

    ``absolute_residual`` reuses ``ConformalCalibrator`` (one constant radius). ``pixelwise`` takes
    the ``ceil((n+1)(1-alpha))``-th order statistic of the scores of each ``block x block`` group
    (``block=1`` is one pixel); the radius is ``inf`` where ``n`` is too small for the level.
    """
    _check_score(score)
    if prediction.shape != reference.shape or prediction.dim() != 3:
        raise ConfigurationError("calibration stacks must be [N, H, W] and the same shape")
    if score == "absolute_residual":
        if block != 1:
            raise ConfigurationError("block applies to the pixelwise score only")
        q = ConformalCalibrator(alpha=alpha).fit([(prediction, reference)]).quantile
        return torch.full(prediction.shape[1:], q, dtype=prediction.dtype, device=prediction.device)
    n, h, w = prediction.shape
    if block < 1 or h % block or w % block:
        raise ConfigurationError(f"block={block} must be >= 1 and divide the {h}x{w} image")
    if not 0.0 < alpha < 1.0:
        raise ConfigurationError(f"alpha must lie in (0, 1), got {alpha!r}")
    scores = (prediction - reference).abs()
    pooled = scores.reshape(n, h // block, block, w // block, block).permute(1, 3, 0, 2, 4)
    pooled = pooled.reshape(h // block, w // block, n * block * block)
    count = pooled.shape[-1]
    k = math.ceil((count + 1) * (1.0 - alpha))
    if k > count:
        radius = torch.full(
            pooled.shape[:2], float("inf"), dtype=scores.dtype, device=scores.device
        )
    else:
        radius = kthvalue(pooled, k, dim=-1)
    return radius.repeat_interleave(block, 0).repeat_interleave(block, 1)


def coverage_and_width_maps(
    prediction: Tensor, reference: Tensor, half_width: Tensor, *, score: str
) -> ConformalMaps:
    """Accumulate ``inside`` counts and half-widths per pixel over ``[N, H, W]`` stacks.

    Under ``score='absolute_residual'`` the radius is one constant, so the width map is constant by
    construction and ``width_is_constant_by_construction`` is True: the figure must say so.
    """
    _check_score(score)
    if prediction.shape != reference.shape or prediction.dim() != 3:
        raise ConfigurationError("test stacks must be [N, H, W] and the same shape")
    if half_width.shape not in (prediction.shape[1:], prediction.shape):
        raise ConfigurationError(
            f"half_width {tuple(half_width.shape)} is neither [H, W] nor [N, H, W]"
        )
    inside = (reference - prediction).abs() <= half_width
    width = 2.0 * half_width
    return ConformalMaps(
        coverage=inside.to(prediction.dtype).mean(0),
        width=width.mean(0) if width.dim() == 3 else width,
        width_is_constant_by_construction=score == "absolute_residual",
    )


class ConformalMapAccumulator:
    """Count-weighted fold of ``coverage_and_width_maps`` over test batches (one constant radius).

    Cost: per batch on device, no host sync; ``finalize`` returns device tensors.
    """

    def __init__(self) -> None:
        self._coverage: Tensor | None = None
        self._width: Tensor | None = None
        self._n = 0

    @staticmethod
    def _stack(x: Tensor) -> Tensor:
        if x.dim() == 4:  # [B, C, H, W]: channels count as scans
            return x.reshape(-1, *x.shape[-2:])
        if x.dim() != 3:
            raise ConfigurationError(f"conformal maps need [N, H, W] or [B, C, H, W]; got {tuple(x.shape)}")
        return x

    def update(self, prediction: Tensor, reference: Tensor, half_width: float) -> None:
        pred, ref = self._stack(prediction.detach()), self._stack(reference.detach())
        real = (pred.real if pred.is_complex() else pred).dtype
        radius = torch.full(pred.shape[1:], half_width, dtype=real, device=pred.device)
        maps = coverage_and_width_maps(pred, ref, radius, score="absolute_residual")
        n = pred.shape[0]
        cov, width = maps.coverage.double() * n, maps.width.double() * n
        self._coverage = cov if self._coverage is None else self._coverage + cov
        self._width = width if self._width is None else self._width + width
        self._n += n

    def finalize(self) -> ConformalMaps:
        if self._coverage is None:
            raise ConfigurationError("no test batches were accumulated; the conformal maps are undefined")
        return ConformalMaps(
            coverage=(self._coverage / self._n).float(),
            width=(self._width / self._n).float(),
            width_is_constant_by_construction=True,
        )
