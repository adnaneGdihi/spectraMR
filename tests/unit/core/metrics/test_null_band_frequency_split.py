"""Unmeasured-k-space error split into equal-count frequency bands."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.null_band_frequency_split import BAND_METRICS, BANDS, band_errors
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.unit

SIZE = 64


def _image() -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
    img = ((yy / 0.8) ** 2 + (xx / 0.6) ** 2 < 1).float()
    img = img + 0.3 * torch.sign(torch.sin(25 * xx)) * (img > 0)
    return img.to(torch.complex64)[None, None]


def _central_rows(rows: int) -> torch.Tensor:
    mask = torch.zeros(1, 1, SIZE, SIZE)
    mask[..., SIZE // 2 - rows // 2 : SIZE // 2 + rows // 2, :] = 1.0
    return mask


def _variable_density() -> torch.Tensor:
    """Fully measured disk of radius 20: fixed shells inside it would all be empty."""
    yy, xx = torch.meshgrid(
        torch.arange(SIZE) - SIZE // 2, torch.arange(SIZE) - SIZE // 2, indexing="ij"
    )
    return (torch.sqrt(yy.float() ** 2 + xx.float() ** 2) < 20).float()[None, None]


def _score(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    ctx = MetricContext(mask=mask)
    return {name: float(cls()(pred, target, context=ctx)) for name, cls in BAND_METRICS.items()}


def test_every_band_is_registered() -> None:
    for name, _ in BANDS:
        assert MetricsRegistry.is_registered(name)


@pytest.mark.parametrize("mask", [_central_rows(8), _central_rows(2), _variable_density()])
def test_exact_is_zero_and_zero_filled_is_one_on_every_mask(mask: torch.Tensor) -> None:
    """No band is ever empty or nan, whatever the mask leaves out."""
    target = _image()
    exact = _score(target, target, mask)
    zero_filled = _score(ifft2c(fft2c(target) * mask), target, mask)
    for name in BAND_METRICS:
        assert math.isfinite(exact[name]) and math.isfinite(zero_filled[name])
        assert exact[name] == pytest.approx(0.0, abs=1e-4)
        assert zero_filled[name] == pytest.approx(1.0, abs=1e-4)


def test_a_low_pass_reconstruction_fails_the_outer_band_first() -> None:
    """The cohort's shape: the inner missing content recovered, the outer blurred away."""
    target, mask = _image(), _central_rows(8)
    k = fft2c(target)
    yy, xx = torch.meshgrid(
        torch.arange(SIZE) - SIZE // 2, torch.arange(SIZE) - SIZE // 2, indexing="ij"
    )
    keep = (torch.sqrt(yy.float() ** 2 + xx.float() ** 2) < 14).to(torch.complex64)
    scores = _score(ifft2c(k * mask + k * (1 - mask) * keep), target, mask)
    assert scores["null_band_nrmse_outer"] == pytest.approx(1.0, abs=1e-4)
    # middle and outer are both ~1.0 here; the tolerance absorbs float32 summation order.
    assert (
        scores["null_band_nrmse_inner"]
        < scores["null_band_nrmse_middle"]
        <= scores["null_band_nrmse_outer"] + 1e-5
    )


def test_the_bands_split_the_unmeasured_bins_in_equal_thirds() -> None:
    """A uniform 50 % error everywhere reads 0.5 in every band: the bands partition the same bins."""
    mask = _central_rows(8)
    target = _image()
    errs = band_errors(target * 1.5, target, mask)
    assert all(e == pytest.approx(0.5, abs=1e-4) for e in errs)


def test_without_a_mask_the_metric_has_no_value() -> None:
    cls = BAND_METRICS["null_band_nrmse_outer"]
    assert math.isnan(cls()(_image(), _image(), context=MetricContext()))


def test_the_cold_diffusion_validation_seam_computes_every_band() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    for name, _ in BANDS:
        assert name in DiffusionTrainingStrategy._MEASUREMENT_AWARE_METRICS


def _loop_oracle(prediction, target, mask, acquirable=None) -> list[float]:
    """The per-sample ``nonzero`` loop the vectorised split replaced, for value identity."""
    from spectramr.core.metrics.null_band_frequency_split import NUM_BANDS, _radius, _unmeasured

    k_pred, k_tgt = fft2c(prediction)[:, 0], fft2c(target)[:, 0]
    batch, height, width = k_tgt.shape
    radius = _radius(height, width, k_tgt.device).flatten()
    unmeasured = _unmeasured(mask, batch, height, width, k_tgt.device)
    if acquirable is not None:
        unmeasured = unmeasured & acquirable
    err = (k_pred - k_tgt).abs().pow(2).reshape(batch, -1)
    ref = k_tgt.abs().pow(2).reshape(batch, -1)
    err_sum, ref_sum = torch.zeros(NUM_BANDS), torch.zeros(NUM_BANDS)
    for b in range(batch):
        idx = unmeasured[b].flatten().nonzero().flatten()
        if idx.numel() == 0:
            continue
        ordered = idx[torch.argsort(radius[idx], stable=True)]
        for band, part in enumerate(torch.tensor_split(ordered, NUM_BANDS)):
            err_sum[band] += err[b, part].sum()
            ref_sum[band] += ref[b, part].sum()
    return [float(v) for v in torch.where(ref_sum > 0, (err_sum / ref_sum).sqrt(), float("nan"))]


@pytest.mark.parametrize(("height", "width"), [(64, 64), (17, 13), (20, 31)])
def test_the_vectorised_split_matches_the_loop(height: int, width: int) -> None:
    """Ragged per-sample masks whose unmeasured counts are not multiples of three."""
    g = torch.Generator().manual_seed(height * width)
    shape = (3, 1, height, width)
    target = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
    pred = target + 0.3 * torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
    mask = (torch.rand(3, 1, height, 1, generator=g) > 0.55).float().expand(shape)
    acquirable = torch.ones(3, height, width, dtype=torch.bool)
    acquirable[1, :3] = False
    for acq in (None, acquirable):
        torch.testing.assert_close(
            band_errors(pred, target, mask, acq), _loop_oracle(pred, target, mask, acq), rtol=1e-5, atol=0
        )


def test_never_acquired_lines_are_in_no_band() -> None:
    """A prediction that fills lines the scanner never wrote is not scored for it."""
    from spectramr.core.metrics.acquired_bin_error import acquirable_bins

    k = fft2c(_image())
    k[..., :6, :] = 0
    target, mask = ifft2c(k), _central_rows(8)
    acquirable = acquirable_bins(k)
    filled = k * mask
    filled[..., :6, :] = fft2c(_image() * 0.7)[..., :6, :]
    with_plane = band_errors(ifft2c(filled), target, mask, acquirable)
    assert with_plane == pytest.approx(band_errors(ifft2c(k * mask), target, mask, acquirable), rel=1e-5)
    # PLANTED: without the plane the never-acquired rows are graded as unmeasured content.
    assert band_errors(ifft2c(filled), target, mask) != pytest.approx(with_plane, rel=1e-3)


def test_a_band_without_target_energy_is_nan() -> None:
    zero = torch.zeros(1, 1, SIZE, SIZE, dtype=torch.complex64)
    assert all(math.isnan(v) for v in band_errors(_image(), zero, _central_rows(8)))
    scores = _score(_image(), zero, _central_rows(8))
    assert all(math.isnan(v) for v in scores.values())


def test_the_three_bands_share_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    import spectramr.core.metrics.null_band_frequency_split as nb

    calls = []
    real = nb.band_ratios
    monkeypatch.setattr(nb, "band_ratios", lambda *a: calls.append(1) or real(*a))
    target, mask = _image(), _central_rows(8)
    _score(target * 1.5, target, mask)
    assert len(calls) == 1


def test_the_bands_score_inference_tensors() -> None:
    """sim2rank scores under inference_mode, where tensors have no version counter."""
    target = _image()
    pred = ifft2c(fft2c(target) * _central_rows(16))
    expected = _score(pred, target, _central_rows(16))
    with torch.inference_mode():
        got = _score(pred.clone(), target.clone(), _central_rows(16))
    assert got == pytest.approx(expected, nan_ok=True)


def test_band_ratios_rank_radius_through_spectramr_io_like_stable_torch() -> None:
    from spectramr.core.metrics import null_band_frequency_split as nb
    from tests.utils.select_spy import observe_select

    g = torch.Generator().manual_seed(2)
    pred = torch.randn(2, 2, 8, 8, generator=g)
    tgt = torch.randn(2, 2, 8, 8, generator=g)
    mask = torch.zeros(2, 1, 8, 8)
    mask[..., 3:5] = 1.0
    nb._radius_order.cache_clear()
    with observe_select() as calls:
        first = nb.band_ratios(pred, tgt, mask)
        again = nb.band_ratios(pred, tgt, mask)
    assert calls == ["select:argsort"]  # the order depends on the shape alone, so it is kept
    assert torch.equal(first, again)
    r = nb._radius(8, 8, torch.device("cpu")).flatten()
    assert torch.equal(nb.argsort(r), torch.argsort(r, stable=True))
