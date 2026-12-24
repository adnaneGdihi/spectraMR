"""SPEC-LIFECYCLE-001 U5: pixelwise split-conformal half-widths and the coverage and width maps."""

import subprocess
import sys

import pytest
import torch
from scipy.stats import binom

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.conformal_maps import (
    ConformalMapAccumulator,
    calibrate_half_width,
    coverage_and_width_maps,
)


def test_absolute_residual_width_map_is_constant_by_construction():
    pred, ref = torch.zeros(4, 8, 8), torch.randn(4, 8, 8)
    maps = coverage_and_width_maps(pred, ref, torch.full((8, 8), 1.5), score="absolute_residual")
    assert maps.width_is_constant_by_construction and maps.width.unique().numel() == 1


def test_coverage_map_counts_the_pixels_inside_the_interval():
    pred, ref = torch.zeros(2, 2, 2), torch.zeros(2, 2, 2)
    ref[:, 0, 0] = 5.0
    maps = coverage_and_width_maps(pred, ref, torch.ones(2, 2), score="absolute_residual")
    assert maps.coverage[0, 0] == 0.0 and maps.coverage[1, 1] == 1.0


@pytest.mark.parametrize("score", ["absolute_residual", "pixelwise"])
def test_pixelwise_coverage_is_inside_the_exact_binomial_interval(score):
    # n=19, alpha=0.1 -> k=18, P(cover)=k/(n+1)=0.9 exactly; one test draw per iid pixel.
    g = torch.Generator().manual_seed(0)
    h = w = 64
    cal = torch.randn(19, h, w, generator=g)
    test = torch.randn(1, h, w, generator=g)
    zero = torch.zeros_like(cal)
    radius = calibrate_half_width(zero, cal, 0.1, score=score)
    maps = coverage_and_width_maps(torch.zeros_like(test), test, radius, score=score)
    inside = int(maps.coverage.sum().item())
    lo, hi = binom.interval(0.999, h * w, 0.9)
    assert lo <= inside <= hi


def test_pixelwise_width_varies_with_local_noise_scale_and_absolute_does_not():
    g = torch.Generator().manual_seed(1)
    scale = torch.ones(8, 8)
    scale[:, 4:] = 4.0
    cal = torch.randn(99, 8, 8, generator=g) * scale
    zero = torch.zeros_like(cal)
    pix = calibrate_half_width(zero, cal, 0.1, score="pixelwise", block=4)
    assert pix[:, 4:].mean() > 2 * pix[:, :4].mean()
    assert calibrate_half_width(zero, cal, 0.1, score="absolute_residual").unique().numel() == 1


def test_too_few_calibration_scans_give_an_infinite_radius_not_a_clamped_one():
    z = torch.zeros(5, 4, 4)
    assert torch.isinf(calibrate_half_width(z, torch.randn(5, 4, 4), 0.1, score="pixelwise")).all()


def test_unknown_score_and_bad_block_raise():
    z = torch.zeros(5, 4, 4)
    with pytest.raises(ConfigurationError, match="unknown conformal map score"):
        calibrate_half_width(z, z, 0.1, score="mystery")
    with pytest.raises(ConfigurationError, match="divide"):
        calibrate_half_width(z, z, 0.1, score="pixelwise", block=3)
    with pytest.raises(ConfigurationError, match="unknown conformal map score"):
        coverage_and_width_maps(z, z, torch.ones(4, 4), score="mystery")


def test_the_figure_is_registered_and_reachable_from_a_cold_import():
    code = (
        "import spectramr.infrastructure.reporting.plotters as p;"
        "print('fig_conformal_maps' in p.list_available())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-1] == "True"


def test_the_streamed_maps_equal_the_one_shot_maps_over_the_whole_stack():
    g = torch.Generator().manual_seed(2)
    pred, ref = torch.zeros(6, 4, 4), torch.randn(6, 4, 4, generator=g)
    whole = coverage_and_width_maps(pred, ref, torch.full((4, 4), 0.8), score="absolute_residual")
    acc = ConformalMapAccumulator()
    for lo, hi in ((0, 1), (1, 4), (4, 6)):
        acc.update(pred[lo:hi], ref[lo:hi], 0.8)
    streamed = acc.finalize()
    assert torch.allclose(streamed.coverage, whole.coverage) and streamed.width_is_constant_by_construction
    assert torch.allclose(streamed.width, whole.width)


def test_channels_count_as_scans_and_an_empty_stream_raises():
    acc = ConformalMapAccumulator()
    acc.update(torch.zeros(2, 3, 4, 4), torch.zeros(2, 3, 4, 4), 1.0)
    assert acc.finalize().coverage.shape == (4, 4)
    with pytest.raises(ConfigurationError, match="undefined"):
        ConformalMapAccumulator().finalize()
    with pytest.raises(ConfigurationError, match="N, H, W"):
        ConformalMapAccumulator().update(torch.zeros(4, 4), torch.zeros(4, 4), 1.0)


def test_pixelwise_radius_is_spectramr_io_kthvalue_and_matches_torch() -> None:
    from spectramr.infrastructure.calibration.conformal_maps import calibrate_half_width
    from tests.utils.select_spy import observe_select

    g = torch.Generator().manual_seed(0)
    pred = torch.randn(40, 4, 4, generator=g)
    ref = pred + torch.randint(-2, 3, (40, 4, 4), generator=g).float()  # integer residuals: ties
    with observe_select() as calls:
        got = calibrate_half_width(pred, ref, 0.1, score="pixelwise", block=2)
    assert "select:kthvalue" in calls
    scores = (pred - ref).abs()
    pooled = scores.reshape(40, 2, 2, 2, 2).permute(1, 3, 0, 2, 4).reshape(2, 2, -1)
    want = torch.kthvalue(pooled, 145, dim=-1).values  # ceil((160 + 1) * 0.9)
    torch.testing.assert_close(got, want.repeat_interleave(2, 0).repeat_interleave(2, 1))
