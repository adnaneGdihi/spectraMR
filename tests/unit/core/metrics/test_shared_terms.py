"""Metrics that read one term of the same tensors compute it once, with unchanged values."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics import (
    acquired_bin_error,
    batch_memo,
    coil_manifold,
    hfen,
    nr_consistency,
    sense_image_metrics,
)
from spectramr.core.metrics.computer import create_validation_metrics_computer
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.evaluation_metrics import ssim_core
from spectramr.core.metrics.sample_scores import per_sample_scores

NULL_BAND = ["nse_hall", "eta_null", "fabrication_excess", "null_band_energy_deficit"]
BANDS = [f"null_band_nrmse_{b}" for b in ("inner", "middle", "outer")]


@pytest.fixture(autouse=True)
def _clear():
    batch_memo.clear()
    with torch.no_grad():
        yield
    batch_memo.clear()


def _spy(monkeypatch, module, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(module, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def _computer(names: list[str], domain: str = "image"):
    config = {"metrics": names, "primary_metric": names[0]}
    return create_validation_metrics_computer(config, device="cpu", domain=domain)


def _images(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    target = torch.rand(batch, 1, 32, 32, generator=g)
    return (target + 0.1 * torch.rand(batch, 1, 32, 32, generator=g)).clamp(0, 1), target


def _mask() -> torch.Tensor:
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., ::3] = 1
    return mask


def _alone(names: list[str], *args, **kwargs) -> dict[str, float]:
    """Each metric scored by its own computer with nothing held."""
    out = {}
    for name in names:
        batch_memo.clear()
        out[name] = _computer([name]).compute(*args, **kwargs)[name]
    batch_memo.clear()
    return out


@pytest.mark.parametrize("per_slice", [False, True])
def test_null_band_family_takes_one_spectrum_per_image(monkeypatch, per_slice: bool) -> None:
    pred, target = _images()
    ctx = MetricContext(mask=_mask(), signal_domain="image")
    names = NULL_BAND + BANDS
    want = _alone(names, pred, target, context=ctx)
    calls = _spy(monkeypatch, nr_consistency, "_single_channel_complex")
    computer = _computer(names)
    if per_slice:
        with per_sample_scores():
            got = computer.compute(pred, target, context=ctx)
        assert len(calls) == 2 * (1 + pred.shape[0])  # the batch and each slice, two images
    else:
        got = computer.compute(pred, target, context=ctx)
        assert len(calls) == 2
    assert {k: float(got[k]) for k in names} == want
    assert all(v == v for v in want.values())


def test_ssim_and_clinical_ssim_share_the_window_moments(monkeypatch) -> None:
    pred, target = _images()
    names = ["ssim", "clinical_ssim"]
    want = _alone(names, pred, target)
    calls = _spy(monkeypatch, ssim_core, "_pair_moments")
    got = _computer(names).compute(pred, target)
    assert len(calls) == 1
    assert {k: got[k] for k in names} == want


def test_hfen_filters_one_reference_for_two_predictions(monkeypatch) -> None:
    pred, target = _images()
    zero_filled = pred * 0.5
    want = [_alone(["hfen"], x, target)["hfen"] for x in (zero_filled, pred)]
    calls = _spy(monkeypatch, hfen.HFENMetric, "_apply_log")
    computer = _computer(["hfen"])
    got = [computer.compute(x, target)["hfen"] for x in (zero_filled, pred)]
    assert len(calls) == 3
    assert got == want


def test_acquired_and_unacquired_share_one_pass(monkeypatch) -> None:
    g = torch.Generator().manual_seed(1)
    target = torch.randn(2, 3, 32, 32, dtype=torch.complex64, generator=g)
    pred = target + 0.1 * torch.randn(2, 3, 32, 32, dtype=torch.complex64, generator=g)
    calls = _spy(monkeypatch, acquired_bin_error, "bin_ratios")
    ctx = MetricContext(mask=_mask(), pred_kspace=pred, signal_domain="kspace")
    names = ["acquired_bin_nrmse", "unacquired_bin_nrmse"]
    got = _computer(names, domain="kspace").compute(pred, target, context=ctx)
    assert len(calls) == 1
    want = acquired_bin_error.bin_ratios(pred, target, _mask())
    assert [got[n] for n in names] == [float(v) for v in want]


def test_the_reference_slices_and_their_moments_serve_both_predictions(monkeypatch) -> None:
    pred, target = _images()
    zero_filled = pred * 0.5
    computer = _computer(["ssim"])
    with per_sample_scores():
        want = [computer.compute(x, target)["ssim"].samples for x in (zero_filled, pred)]
        batch_memo.clear()
        calls = _spy(monkeypatch, ssim_core, "_image_moments")
        got = [computer.compute(x, target)["ssim"].samples for x in (zero_filled, pred)]
    # The batch and each slice: one reference and two predictions.
    assert len(calls) == 3 * (1 + pred.shape[0])
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_sense_columns_and_the_sense_transform_grade_the_same_tensors(monkeypatch) -> None:
    g = torch.Generator().manual_seed(2)
    target = torch.randn(2, 3, 32, 32, dtype=torch.complex64, generator=g)
    maps = torch.randn(2, 3, 32, 32, dtype=torch.complex64, generator=g)
    pred = torch.randn(2, 2, 32, 32, generator=g)
    combines = _spy(monkeypatch, sense_image_metrics, "_sense_combine")
    pair = [
        sense_image_metrics.sense_magnitudes(
            *sense_image_metrics.sense_scoring_pair(pred, target, maps, metric=name)
        )
        for name in ("sense_ssim", "sense_magnitude")
    ]
    assert len(combines) == 1
    assert pair[0][0] is pair[1][0] and pair[0][1] is pair[1][1]
    weighted = sense_image_metrics.sense_scoring_pair(
        pred, target, maps, metric="sense_weighted_magnitude"
    )[1]
    assert not torch.equal(weighted.abs(), pair[0][1])


def test_unit_maps_are_formed_once_per_maps(monkeypatch) -> None:
    maps = torch.randn(1, 3, 8, 8, dtype=torch.complex64)
    calls = _spy(monkeypatch, coil_manifold, "_unit_maps_of")
    first = coil_manifold.unit_maps(maps)
    assert coil_manifold.unit_maps(maps) is first and len(calls) == 1
