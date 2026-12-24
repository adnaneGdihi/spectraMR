"""The validation pass reports a judge ratio as pooled sums, not as a mean of batch ratios.

Driven through ``_pass_values``, the function ``_run_validation`` calls for its pass values,
so removing its ``pool_ratio_columns`` call turns these red: each batch's own value is a
placeholder (9.0) the pooled value never equals.
"""

from __future__ import annotations

import pytest

from spectramr.pipelines.training.validation import aggregation

U = "val_ring_unsupported_power_high_unmeasured"


def _pass(rows: list[tuple[dict, int]]) -> dict[str, float]:
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for row, batch_n in rows:
        aggregation._accumulate_finite_metrics(accum, finite, seen, row, batch_n)
    return aggregation._pass_values(accum, finite, seen)[0]


def test_two_batches_of_unequal_signal_pool_their_sums() -> None:
    """PLANTED: the mean of batch ratios (1.0 and 0.1 -> 0.55) is not the pooled 4/31."""
    rows = [
        ({U: 1.0, f"{U}_num": 1.0 / 2, f"{U}_den": 1.0 / 2}, 2),
        ({U: 0.1, f"{U}_num": 3.0 / 2, f"{U}_den": 30.0 / 2}, 2),
    ]
    assert _pass(rows)[U] == pytest.approx((1.0 + 3.0) / (1.0 + 30.0))


def test_a_flair_batch_contributes_nothing_to_the_sums() -> None:
    """Its batch value is NaN and its sums are zero; the pass is the T1 batch's ratio."""
    rows = [
        ({U: 9.0, f"{U}_num": 1.0, f"{U}_den": 2.0}, 4),
        ({U: float("nan"), f"{U}_num": 0.0, f"{U}_den": 0.0}, 4),
    ]
    assert _pass(rows)[U] == pytest.approx(0.5)


def test_unequal_batches_pool_exactly_by_slice_count() -> None:
    """Batches of 4 and 1 slices (sums 4/8 and 3/2) pool to exactly 7/10."""
    rows = [
        ({U: 9.0, f"{U}_num": 4.0 / 4, f"{U}_den": 8.0 / 4}, 4),
        ({U: 9.0, f"{U}_num": 3.0 / 1, f"{U}_den": 2.0 / 1}, 1),
    ]
    assert _pass(rows)[U] == pytest.approx(0.7)


def test_the_validation_pass_takes_its_values_from_pass_values() -> None:
    """The production caller: ``_run_validation`` must route its pass values through here."""
    from tests.fixtures.pipeline_source import function_source

    source = function_source("summarise_validation")
    assert "_pass_values(val_accum, val_finite, val_seen)" in source


def _selected(rows: list[tuple[dict, int]], samples: int) -> dict[str, float]:
    """The pass values with ``U`` as the selection column, as ``summarise_validation`` stamps them."""
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for row, batch_n in rows:
        aggregation._accumulate_finite_metrics(accum, finite, seen, row, batch_n)
    avg = aggregation._pass_values(accum, finite, seen)[0]
    aggregation._apply_monitor_coverage(avg, U, finite, seen, samples)
    return avg


def test_a_pooled_selection_column_survives_a_flair_batch() -> None:
    """PLANTED: counting finite per-batch placeholders made every pass with a FLAIR batch
    unselectable, although its pooled value is defined."""
    rows = [
        ({U: 9.0, f"{U}_num": 1.0, f"{U}_den": 2.0}, 4),
        ({U: float("nan"), f"{U}_num": 0.0, f"{U}_den": 0.0}, 4),
    ]
    avg = _selected(rows, samples=8)
    assert avg[U] == pytest.approx(0.5)
    assert avg["val_monitor_coverage"] == pytest.approx(1.0)


def test_a_pooled_selection_column_some_batch_never_emitted_is_not_selectable() -> None:
    rows = [({U: 9.0, f"{U}_num": 1.0, f"{U}_den": 2.0}, 4), ({"val_psnr": 30.0}, 4)]
    avg = _selected(rows, samples=8)
    assert avg[U] != avg[U]  # nan
    assert avg["val_monitor_coverage"] == pytest.approx(0.5)


def test_a_pooled_selection_column_with_no_eligible_slice_is_not_selectable() -> None:
    """Every batch is FLAIR: the pooled denominator is zero, so the pass has nothing to rank."""
    rows = [({U: float("nan"), f"{U}_num": 0.0, f"{U}_den": 0.0}, 4)] * 2
    avg = _selected(rows, samples=8)
    assert avg[U] != avg[U]  # nan
