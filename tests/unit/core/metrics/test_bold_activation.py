"""The activation metrics against a series whose activation is known in closed form."""

import math

import pytest
import torch

from spectramr.core.metrics.bold_activation import (
    BoldActivationDice,
    BoldAmplitudeError,
    fit_glm,
)
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry

T, N, TE = 60, 12, 0.03


def _run(noise: float = 1e-4, share: float = 1.0):
    """``series [2, T, N, N]`` whose signal rises by ``share`` of the true amplitude, and the truth."""
    gen = torch.Generator().manual_seed(0)
    t = torch.arange(T, dtype=torch.float32)
    design = torch.stack([(t % 20 >= 10).float(), (t % 14 < 5).float()], -1).expand(2, T, 2)
    amplitude = torch.zeros(2, 2, N, N)
    amplitude[:, 0, 2:5, 2:5] = 0.8
    amplitude[:, 1, 7:10, 6:10] = 0.5
    base = torch.zeros(2, 1, N, N)
    base[..., 1:-1, 1:-1] = torch.tensor([1.0, 40.0]).view(2, 1, 1, 1)  # the scale is not read
    rise = torch.einsum("btk,bkhw->bthw", design, amplitude) * TE * share
    drift = 0.02 * torch.linspace(-1, 1, T).view(1, T, 1, 1)
    series = base * (1 + rise + drift + noise * torch.randn(2, T, N, N, generator=gen))
    truth = MetricContext(
        bold_design=design, bold_amplitude=amplitude,
        bold_activation=(amplitude.sum(1, keepdim=True) > 0).float(),
        bold_te_s=torch.full((2,), TE),
    )  # fmt: skip
    return series, truth


@pytest.mark.parametrize(("share", "error"), [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0), (-1.0, 2.0)])
def test_the_amplitude_error_is_the_lost_share(share, error):
    series, truth = _run(share=share)
    assert float(BoldAmplitudeError()(series, context=truth)) == pytest.approx(error, abs=0.02)


def test_dice_finds_the_active_voxels_and_no_deactivation():
    series, truth = _run()
    assert float(BoldActivationDice()(series, context=truth)) > 0.95
    series, truth = _run(share=-1.0)
    assert float(BoldActivationDice()(series, context=truth)) < 0.1
    series, truth = _run(noise=1.0)
    assert float(BoldActivationDice()(series, context=truth)) < 0.2


def test_a_noiseless_series_finds_every_active_voxel():
    """The library gives t = 0 where a fit leaves no residual; the metric's noise floor must not."""
    series, truth = _run(noise=0.0)
    assert float(BoldActivationDice()(series.double(), context=truth)) == 1.0


def test_a_run_without_active_voxels_is_skipped():
    series, truth = _run()
    truth = MetricContext(
        bold_design=truth.bold_design, bold_te_s=truth.bold_te_s,
        bold_amplitude=torch.zeros(2, 2, N, N), bold_activation=torch.zeros(2, 1, N, N),
    )  # fmt: skip
    for metric in (BoldAmplitudeError(), BoldActivationDice()):
        assert math.isnan(float(metric(series, context=truth)))


def test_a_noiseless_constant_series_has_finite_statistics():
    _, truth = _run()
    beta, t, constant = fit_glm(torch.ones(2, T, N, N), truth.bold_design)
    assert t.isfinite().all() and beta.abs().max() < 1e-6
    torch.testing.assert_close(constant, torch.ones_like(constant))


def test_what_cannot_be_fitted_is_refused():
    series, truth = _run()
    with pytest.raises(ValueError, match=r"real \[B, T, H, W\]"):
        fit_glm(series.to(torch.complex64), truth.bold_design)
    with pytest.raises(ValueError, match="volumes"):
        fit_glm(series[:, :4], truth.bold_design[:, :4])
    with pytest.raises(ValueError, match="design"):
        fit_glm(series[:, :30], truth.bold_design)
    with pytest.raises(ValueError, match="bold_design"):
        BoldAmplitudeError()(series, context=MetricContext())


def test_the_registry_holds_both_with_their_direction_and_needs():
    for name, higher in (("bold_amplitude_error", False), ("bold_activation_dice", True)):
        metric = MetricsRegistry.get(name)
        assert metric.higher_is_better is higher
        assert MetricsRegistry.needs_context(name) and "bold_design" in MetricsRegistry.needs(name)


def test_the_metrics_of_one_batch_share_one_fit(monkeypatch):
    from spectramr.core.metrics import bold_activation as module

    series, truth = _run()
    alone = [float(m()(series, context=truth)) for m in (BoldAmplitudeError, BoldActivationDice)]
    fits = []
    monkeypatch.setattr(module, "fit_glm", lambda *a: (fits.append(1), fit_glm(*a))[1])
    series = series.clone()
    both = [float(m()(series, context=truth)) for m in (BoldAmplitudeError, BoldActivationDice)]
    assert both == alone and len(fits) == 1
    series[:, 0] += 1.0  # an edited series is fitted again
    BoldActivationDice()(series, context=truth)
    assert len(fits) == 2
