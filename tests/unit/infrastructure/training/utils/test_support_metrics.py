"""Image metrics normalised over a support, for the ``eval_keep_reference: full`` rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.infrastructure.training.utils.support_metrics import (
    FAILED_SHARE,
    POINTWISE_LOSSES,
    POINTWISE_METRICS,
    REFERENCE_VOXELS,
    SUPPORT_EXACT_METRICS,
    SupportViews,
    ValidVoxelViews,
    support_metrics,
)

_N = 32


def _images(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    target = 0.5 + torch.rand(1, 1, _N, _N, generator=g)
    return target + 0.05 * torch.randn(1, 1, _N, _N, generator=g), target


def _support(rows: int) -> torch.Tensor:
    s = torch.zeros(1, 1, _N, _N, dtype=torch.bool)
    s[..., :rows, :] = True
    return s


def test_the_same_error_on_a_smaller_support_reads_the_same() -> None:
    """Rows that keep fewer coils have a smaller support; their scores must not improve."""
    pred, target = _images()
    small, large = _support(12), _support(_N)
    # The same per-pixel error and target on the smaller support, zero outside it.
    pred_s, target_s = pred * small, target * small
    names = ("mse", "nmse", "psnr")
    a = support_metrics(pred_s, target_s, small, data_range=2.0, names=names)
    b = support_metrics(
        pred[..., :12, :], target[..., :12, :], large[..., :12, :], data_range=2.0, names=names
    )
    for name in names:
        assert a[name] == pytest.approx(b[name], rel=1e-5), name


def test_the_full_grid_computer_would_inflate_the_smaller_support() -> None:
    """PLANTED: what the ordinary computer reads from the zeroed images."""
    pred, target = _images()
    small = _support(12)
    computer = ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name("psnr")])
    )
    grid = computer.compute(pred * small, target * small, data_range=2.0)["psnr"]
    exact = support_metrics(pred * small, target * small, small, data_range=2.0, names=("psnr",))
    assert grid > exact["psnr"] + 3.0


def test_a_perfect_row_reads_infinite_psnr_and_unit_ssim() -> None:
    _, target = _images()
    out = support_metrics(target, target, _support(20), data_range=2.0, names=SUPPORT_EXACT_METRICS)
    assert out["psnr"] == float("inf") and out["mse"] == 0.0 and out["nmse"] == 0.0
    assert out["ssim"] == pytest.approx(1.0, abs=1e-6)


def test_ssim_never_reads_the_zeroed_outside() -> None:
    pred, target = _images()
    support = _support(20)
    inside = support_metrics(
        pred * support, target * support, support, data_range=2.0, names=("ssim",)
    )
    garbage = target.clone()
    garbage[~support] = 100.0
    other = support_metrics(pred * support, garbage, support, data_range=2.0, names=("ssim",))
    assert inside["ssim"] == pytest.approx(other["ssim"], rel=1e-6)


def test_views_score_the_configured_exact_metrics_and_refuse_when_none_is() -> None:
    pred, target = _images()
    views = SupportViews(pred, target, None, None, _support(20))

    def computer(*names: str) -> SimpleNamespace:
        return SimpleNamespace(get_metric_names=lambda: list(names))

    out = views.compute(computer("psnr", "hfen", "ssim"), data_range=2.0)
    assert set(out) == {"psnr", "ssim"}
    assert set(views.compute(computer("psnr", "ssim"), data_range=2.0, only=("psnr",))) == {"psnr"}
    with pytest.raises(ValueError, match="configures none of them"):
        views.compute(computer("hfen"), data_range=2.0)


def _computer(*names: str) -> ValidationMetricsComputer:
    specs = [MetricSpec.from_name(n) for n in names]
    return ValidationMetricsComputer(config=ValidationMetricsConfig(metrics=specs))


def _fit(n: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(3)
    target = 100 + 50 * torch.rand(n, 1, 8, 8, generator=g)
    return target + 5 * torch.randn(n, 1, 8, 8, generator=g), target


@pytest.mark.parametrize("name", sorted(POINTWISE_METRICS))
def test_a_pointwise_metric_does_not_read_the_voxel_order(name: str) -> None:
    """The property the set claims; a metric that reads neighbours fails it."""
    pred, target = _fit(1)
    order = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    mixed = [t.flatten()[order].view(1, 1, 1, 64) for t in (pred, target)]
    computer = _computer(name)
    want = computer.compute(pred, target, data_range=200.0)[name]
    assert computer.compute(*mixed, data_range=200.0)[name] == pytest.approx(want, rel=1e-5)


def test_a_pointwise_loss_does_not_read_the_voxel_order() -> None:
    from spectramr.models.losses.registry import LossRegistry

    pred, target = _fit(1)
    order = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    mixed = [t.flatten()[order].view(1, 1, 1, 64) for t in (pred, target)]
    for name in sorted(POINTWISE_LOSSES):
        loss = LossRegistry.create(name)
        torch.testing.assert_close(loss(*mixed), loss(pred, target))


def test_failed_voxels_leave_the_scores_and_are_counted() -> None:
    pred, target = _fit(1)
    clean = pred.clone()
    target[..., 0, :] = float("nan")  # no reference there: not a failure
    pred[..., 1, :4] = float("nan")
    scores = ValidVoxelViews(pred, target).compute(_computer("mae"))
    valid = torch.isfinite(pred) & torch.isfinite(target)
    assert scores["mae"] == pytest.approx(float((clean - target)[valid].abs().mean()), rel=1e-5)
    assert scores[FAILED_SHARE] == pytest.approx(4 / 56)


def test_failing_on_the_worst_voxels_lowers_the_error_and_raises_the_share() -> None:
    pred, target = _fit(1)
    hidden = pred.clone()
    error = (pred - target).abs()
    hidden[error > error.median()] = float("nan")
    honest, gamed = (ValidVoxelViews(p, target).compute(_computer("mae")) for p in (pred, hidden))
    assert gamed["mae"] < honest["mae"] and honest[FAILED_SHARE] == 0
    assert gamed[FAILED_SHARE] > 0.4


def _pass_values(pred: torch.Tensor, target: torch.Tensor, batch: int) -> dict[str, float]:
    """The validation pass's own aggregation over batches of ``batch`` items."""
    from spectramr.pipelines.training.validation import aggregation

    sums: tuple[dict, dict, dict] = ({}, {}, {})
    for i in range(0, len(pred), batch):
        part = ValidVoxelViews(pred[i : i + batch], target[i : i + batch])
        scores = part.compute(_computer("mae", "bland_altman_bias"))
        aggregation._accumulate_finite_metrics(*sums, scores, len(pred[i : i + batch]))
    return aggregation._pass_values(*sums)[0]


@pytest.mark.parametrize("batch", [2, 3, 4])
def test_planted_a_pass_score_does_not_depend_on_the_batch_size(batch: int) -> None:
    pred, target = _fit(4)
    pred[2:] += 20.0
    pred[1] = float("nan")  # every fit failed
    target[3] = float("nan")  # no reference at all
    want = _pass_values(pred, target, 1)
    assert _pass_values(pred, target, batch) == pytest.approx(want, rel=1e-6)
    assert want[FAILED_SHARE] == pytest.approx(1 / 3)  # the item without a reference is no item
    assert want[REFERENCE_VOXELS] == 48  # 64, 64, 64 and 0 over the 4 items


def test_planted_a_folded_volume_weighs_by_its_slices() -> None:
    """``batch_n`` counts volumes, and each slice of a volume is an item."""
    from spectramr.pipelines.training.validation import aggregation

    sums: tuple[dict, dict, dict] = ({}, {}, {})
    for slices, error in ((1, 1.0), (3, 5.0)):
        target = torch.full((slices, 1, 4, 4), 100.0)
        scores = ValidVoxelViews(target + error, target).compute(_computer("mae"))
        aggregation._accumulate_finite_metrics(*sums, scores, 1)
    values, skipped = aggregation._pass_values(*sums)
    assert values["mae"] == pytest.approx(4.0) and skipped["mae"] == 0  # by volume: 3.0
    assert set(values) == set(scores)  # the counters are no columns


@pytest.mark.parametrize(("failed", "coverage"), [(0, 1.0), (1, 0.75)])
def test_planted_a_folded_volume_s_failed_slice_makes_the_monitor_unselectable(
    failed: int, coverage: float
) -> None:
    """Four slices over two volumes: a count of volumes would read coverage 3/2 or 4/2."""
    from spectramr.pipelines.training.validation import aggregation

    accum, finite, seen = {}, {}, {}
    for slices, bad in ((1, 0), (3, failed)):
        target = torch.full((slices, 1, 4, 4), 100.0)
        pred = target + 1.0
        pred[:bad] = float("nan")
        scores = ValidVoxelViews(pred, target).compute(_computer("mae"))
        aggregation._accumulate_finite_metrics(accum, finite, seen, scores, 1)
    avg, _ = aggregation._pass_values(accum, finite, seen)
    folded = aggregation._folded_item_count(accum, "mae")
    aggregation._apply_monitor_coverage(avg, "mae", finite, seen, 2, n_folded_items=folded)
    assert avg["val_monitor_coverage"] == coverage
    assert (avg["mae"] != avg["mae"]) is bool(failed)


def test_no_valid_voxel_scores_nan_and_has_no_pair() -> None:
    pred, target = _fit(1)
    views = ValidVoxelViews(torch.full_like(pred, float("nan")), target)
    scores = views.compute(_computer("mae", "nmse"))
    assert scores["mae"] != scores["mae"] and scores["nmse"] != scores["nmse"]
    assert scores[FAILED_SHARE] == 1.0 and views.valid_pairs() == [None]


def test_the_valid_pairs_keep_the_voxel_order_of_each_item() -> None:
    target = torch.arange(24.0).view(3, 1, 2, 4)
    pred = target + 0.5
    pred[0, 0, 0, 1] = pred[1] = target[2, 0, 1, 3] = float("nan")
    pairs = ValidVoxelViews(pred, target).valid_pairs()
    for item, pair in enumerate(pairs):
        valid = torch.isfinite(pred[item]) & torch.isfinite(target[item])
        if item == 1:
            assert pair is None
            continue
        assert torch.equal(pair[0], pred[item][valid].view(1, 1, 1, -1))
        assert torch.equal(pair[1], target[item][valid].view(1, 1, 1, -1))


def test_planted_a_metric_that_reads_neighbours_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\['ssim'\] read neighbourhoods"):
        ValidVoxelViews(*_fit(1)).compute(_computer("mae", "ssim"))


def test_planted_maps_of_another_shape_are_refused() -> None:
    pred, target = _fit(1)
    with pytest.raises(ValueError, match="differ in shape"):
        ValidVoxelViews(pred.expand(1, 2, 8, 8), target).valid_pairs()
