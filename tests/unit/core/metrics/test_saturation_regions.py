"""The saturation effect of a region, against values worked out by hand."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.outcome import MetricNotApplicableError
from spectramr.core.metrics.saturation_regions import (
    SaturationAsymmetryError,
    SaturationMtRatioError,
    effects,
)

OFFSETS = (300.0, -3.5, 3.5, -3.0, 3.0, 2.0)
#: Signals of tissue and lesion at OFFSETS. Asymmetry: tissue (4 + 2) / 2, lesion (8 + 4) / 2 percent.
TISSUE = (2.0, 1.80, 1.72, 1.70, 1.66, 1.4)
LESION = (1.0, 0.90, 0.82, 0.80, 0.76, 0.5)
N = 8


def _scan(tissue=TISSUE, lesion=LESION, offsets=OFFSETS, b1=None):
    images = torch.zeros(1, len(offsets), N, N)
    images[0, :, :, :4] = torch.tensor(tissue)[:, None, None]
    images[0, :, :, 4:6] = torch.tensor(lesion)[:, None, None]
    images[0, :, :, 6:] = 50.0  # fat: in neither region
    regions = torch.zeros(1, 2, N, N)
    regions[0, 0, :, :4], regions[0, 1, :, 4:6] = 1.0, 1.0
    b1 = torch.ones(1, len(offsets)) if b1 is None else torch.tensor([b1])
    return images, MetricContext(
        series_target=images, series_regions=regions,
        series_offsets_ppm=torch.tensor([offsets]), series_b1_ut=b1,
    )  # fmt: skip


def test_the_effects_are_those_of_the_region_means():
    images, truth = _scan()
    asymmetry, ratio = effects(
        images, truth.series_regions, truth.series_offsets_ppm, truth.series_b1_ut
    )
    assert asymmetry[0].tolist() == pytest.approx([3.0, 6.0], abs=1e-4)
    assert ratio[0, 0].item() == pytest.approx(
        100 * (1 - (1.8 + 1.72 + 1.7 + 1.66 + 1.4) / 10), abs=1e-4
    )


def test_an_image_without_a_train_is_the_reference():
    _, truth = _scan((1.6, 2.0), (0.9, 1.0), (10.0, 10.0), (3.0, 0.0))
    _, ratio = effects(
        truth.series_target, truth.series_regions, truth.series_offsets_ppm, truth.series_b1_ut
    )
    assert ratio[0].tolist() == pytest.approx([20.0, 10.0], abs=1e-4)


def test_the_error_is_in_percentage_points_whatever_the_scale():
    images, truth = _scan()
    lost, _ = _scan(TISSUE, (1.0, 0.86, 0.86, 0.78, 0.78, 0.5))  # the lesion's asymmetry is gone
    score = SaturationAsymmetryError()
    assert score(images, context=truth).item() == 0
    assert score(3 * lost, context=truth).item() == pytest.approx(6.0 / 2, abs=1e-4)
    assert SaturationMtRatioError()(3 * images, context=truth).item() == pytest.approx(0, abs=1e-4)


def test_images_as_rows_complex_or_not_score_as_the_item_does():
    images, truth = _scan()
    noisy = images + 0.01 * torch.randn(images.shape, generator=torch.Generator().manual_seed(0))
    want = SaturationAsymmetryError()(noisy, context=truth)
    rows = {k: getattr(truth, f"series_{k}").repeat_interleave(len(OFFSETS), 0)
            for k in ("regions", "offsets_ppm", "b1_ut")}  # fmt: skip
    folded = MetricContext(
        series_target=images.reshape(-1, 1, N, N), **{f"series_{k}": v for k, v in rows.items()}
    )
    magnitude = noisy.reshape(-1, 1, N, N)
    pairs = torch.cat([0.6 * magnitude, 0.8 * magnitude], 1)
    for given in (
        magnitude,
        pairs,
        torch.view_as_complex(pairs.movedim(1, -1).contiguous())[:, None],
    ):
        assert SaturationAsymmetryError()(given, context=folded).item() == pytest.approx(
            want.item(), abs=1e-4
        )
    with pytest.raises(MetricNotApplicableError, match="6 images"):
        SaturationAsymmetryError()(magnitude[:1], context=folded)


def test_a_region_that_is_not_there_does_not_count():
    images, truth = _scan()
    truth.series_regions[:, 1] = 0
    assert SaturationAsymmetryError()(images, context=truth).item() == 0
    _, one_sided = _scan((2.0, 1.0), (1.0, 0.5), (300.0, 3.5))
    assert math.isnan(SaturationAsymmetryError()(one_sided.series_target, context=one_sided).item())


def test_planted_a_prediction_that_is_not_a_number_is_not_hidden():
    images, truth = _scan()
    broken = images.clone()
    broken[0, 1, 0, 0] = float("nan")
    assert math.isnan(SaturationAsymmetryError()(broken, context=truth).item())


def test_planted_a_missing_truth_is_named():
    images, _ = _scan()
    with pytest.raises(ValueError, match="series_regions"):
        SaturationAsymmetryError()(images, context=MetricContext(series_target=images))
