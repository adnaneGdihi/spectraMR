r"""How well a reconstructed CEST or magnetisation transfer series keeps the saturation effect.

An effect is one to a few percent of the signal, which a whole-image score hides, and fat dominates its
voxel map. It is formed here from the mean signals :math:`\bar S` of a region, the exchanging tissue or
the lesion, in the prediction and in the target:

* asymmetry, :math:`100 (\bar S(-d) - \bar S(+d)) / \bar S_0`, the mean over the pairs :math:`\pm d`;
* magnetisation transfer ratio, :math:`100 (1 - \bar S_i / \bar S_0)`, the mean over the other images.

:math:`S_0` is the image without saturation, else the one farthest from water. A score is the mean
absolute difference over the regions that are present, in percentage points. The truth comes from a
simulation; the ``MetricContext.series_*`` fields carry it.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.enums import Task
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason
from spectramr.core.metrics.registry import register_metric

__all__ = [
    "FAR_PPM",
    "SATURATION_METRICS",
    "SERIES_FIELDS",
    "SaturationAsymmetryError",
    "SaturationMtRatioError",
    "effects",
]

SERIES_FIELDS: tuple[str, ...] = (
    "series_target",
    "series_regions",
    "series_offsets_ppm",
    "series_b1_ut",
)
#: The metrics of this module, which read all images of a scan together.
SATURATION_METRICS = frozenset({"saturation_asymmetry_error", "saturation_mt_ratio_error"})
#: Images farther from water than this form no pair of an asymmetry.
FAR_PPM = 20.0


def effects(
    images: torch.Tensor, regions: torch.Tensor, offsets_ppm: torch.Tensor, b1_ut: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(asymmetry, ratio)`` ``[B, R]`` in percent of ``images`` ``[B, I, H, W]`` over ``regions``
    ``[B, R, H, W]``. NaN: an empty region, or a scan that does not define the effect."""
    regions, offsets = regions.double(), offsets_ppm.double()
    means = torch.einsum("bihw,brhw->bri", images.double(), regions)
    means = means / regions.sum((-2, -1))[..., None]
    off = b1_ut <= 0
    first = torch.where(off, torch.inf, offsets.abs()).argmax(1, keepdim=True)
    reference = means.gather(2, first[:, None].expand(-1, means.shape[1], 1))
    means = means / reference
    near = (offsets < 0) & (offsets > -FAR_PPM) & ~off
    pair = torch.isclose(offsets[:, :, None], -offsets[:, None], atol=1e-4, rtol=0.0)
    pair = (pair & near[:, :, None] & ~off[:, None]).double()
    difference = means[..., :, None] - means[..., None, :]
    asymmetry = (difference * pair[:, None]).sum((-2, -1)) / pair.sum((-2, -1))[:, None]
    others = torch.ones_like(offsets).scatter(1, first, 0.0)[:, None]
    ratio = ((1.0 - means) * others).sum(-1) / others.sum(-1)
    return 100.0 * asymmetry, 100.0 * ratio


class _RegionError:
    name: str
    _effect: int
    higher_is_better = False

    def __call__(
        self, prediction: torch.Tensor, target: torch.Tensor | None = None,
        *, context: MetricContext | None = None, **kwargs: Any,
    ) -> torch.Tensor:  # fmt: skip
        del target
        truth: Any = resolve_context(context, kwargs)
        truth.require(self.name, *SERIES_FIELDS)
        offsets = truth.series_offsets_ppm
        images = offsets.shape[1]
        whole, regions, b1 = truth.series_target, truth.series_regions, truth.series_b1_ut
        if whole.shape[1] == 1:  # the images are rows of the batch
            if prediction.shape[0] % images:
                raise MetricNotApplicableError(
                    self.name,
                    NotApplicableReason.MISSING_MEASUREMENT_CONTEXT,
                    f"it reads the {images} images of a scan together",
                )
            offsets, regions, b1 = offsets[::images], regions[::images], b1[::images]
        if prediction.is_complex():
            prediction = prediction.abs()
        elif prediction.shape[1] == 2 * whole.shape[1]:
            prediction = torch.linalg.vector_norm(prediction.unflatten(1, (-1, 2)), dim=2)
        shape = (-1, images, *whole.shape[-2:])
        found, true = (
            effects(x.reshape(shape), regions, offsets, b1)[self._effect]
            for x in (prediction, whole)
        )
        error, known = (found - true).abs(), ~true.isnan()
        return torch.where(known, error, 0.0).sum() / known.sum()


@register_metric(
    "saturation_asymmetry_error",
    direction="lower",
    needs=SERIES_FIELDS,
    tasks=frozenset({Task.RECONSTRUCTION, Task.DENOISING}),
)
class SaturationAsymmetryError(_RegionError):
    """Error of the magnetisation transfer asymmetry of a region, percentage points."""

    name, _effect = "saturation_asymmetry_error", 0


@register_metric(
    "saturation_mt_ratio_error",
    direction="lower",
    needs=SERIES_FIELDS,
    tasks=frozenset({Task.RECONSTRUCTION, Task.DENOISING}),
)
class SaturationMtRatioError(_RegionError):
    """Error of the magnetisation transfer ratio of a region, percentage points."""

    name, _effect = "saturation_mt_ratio_error", 1
