"""A declared not-applicable sample leaves the selection column's coverage count.

Any other non-finite sample still makes the pass unselectable (``test_train_monitor_pos_inf``).
"""

import logging
import math

import pytest
import torch

from spectramr.core.metrics.outcome import NotApplicableReason, NotApplicableSample
from spectramr.pipelines.training.validation import aggregation

KEY = "val_reference_noise_corrected_mse"
NA = NotApplicableSample(NotApplicableReason.NO_ANATOMY_UNDER_COIL_MAPS)


def _pass(rows, as_tensor=False, monitor=KEY):
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for v in rows:
        if as_tensor and not isinstance(v, NotApplicableSample):
            v = torch.tensor(v)
        aggregation._accumulate_finite_metrics(
            accum, finite, seen, {monitor: v, "val_psnr": 30.0}, 1
        )
    avg, skipped = aggregation._pass_values(accum, finite, seen)
    aggregation._apply_monitor_pos_inf(avg, monitor, accum)
    aggregation._apply_monitor_coverage(
        avg,
        monitor,
        finite,
        seen,
        len(rows),
        n_not_applicable=aggregation._not_applicable_count(accum, monitor),
    )
    return avg, skipped, accum


@pytest.mark.parametrize("as_tensor", [False, True])
def test_not_applicable_samples_leave_the_count_and_the_pass_is_selectable(as_tensor, caplog):
    finite = [0.1 * (i + 1) for i in range(12)]
    rows = finite[:4] + [NA] * 3 + finite[4:]
    with caplog.at_level(logging.WARNING, logger=aggregation.logger.name):
        avg, skipped, _ = _pass(rows, as_tensor)
    assert avg[KEY] == pytest.approx(sum(finite) / 12)
    assert avg["val_monitor_coverage"] == 1.0
    assert avg["val_monitor_samples_not_applicable"] == 3
    assert skipped[KEY] == 0
    assert avg["val_psnr"] == pytest.approx(30.0)
    assert not [r for r in caplog.records if KEY in r.getMessage()]


def test_a_real_nan_beside_not_applicable_samples_is_still_unselectable(caplog):
    rows = [0.4] * 11 + [NA] * 3 + [math.nan]
    with caplog.at_level(logging.WARNING, logger=aggregation.logger.name):
        avg, skipped, _ = _pass(rows)
    assert math.isnan(avg[KEY])
    assert avg["val_monitor_coverage"] == pytest.approx(11 / 12)
    assert avg["val_monitor_samples_not_applicable"] == 3
    assert skipped[KEY] == 1
    assert any("11 of 12 applicable" in r.getMessage() for r in caplog.records)


def test_every_sample_not_applicable_is_unselectable_with_its_own_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=aggregation.logger.name):
        avg, skipped, _ = _pass([NA] * 5)
    assert math.isnan(avg[KEY])
    assert avg["val_monitor_coverage"] == 0.0
    assert avg["val_monitor_samples_not_applicable"] == 5
    assert skipped[KEY] == 0
    assert any("not applicable to any of the 5" in r.getMessage() for r in caplog.records)


def test_a_reciprocal_column_keeps_the_declaration():
    key = "val_nex_equivalent"
    avg, skipped, _ = _pass([2.0, NA, 4.0, NA], monitor=key)
    assert avg[key] == pytest.approx(1.0 / ((0.5 + 0.25) / 2))
    assert avg["val_monitor_coverage"] == 1.0
    assert skipped[key] == 0


def test_the_pos_inf_rule_still_wins():
    avg, _, _ = _pass([NA, math.inf, 0.4, NA])
    assert avg[KEY] == math.inf
    assert avg["val_monitor_samples_not_applicable"] == 2


def test_a_pass_without_declarations_stamps_a_zero_count():
    avg, _, accum = _pass([0.2, 0.4])
    assert avg["val_monitor_samples_not_applicable"] == 0.0
    assert not any(k.endswith("::not_applicable") for k in accum)


def test_the_counter_is_not_a_reported_column():
    avg, _, accum = _pass([0.2, NA])
    assert KEY + "::not_applicable" in accum
    assert not any(k.endswith("::not_applicable") for k in avg)


def test_a_declared_exclusion_of_another_column_does_not_touch_the_monitor():
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for v in (NA, 2.0):
        aggregation._accumulate_finite_metrics(accum, finite, seen, {"other": v, KEY: 0.1}, 1)
    avg, skipped = aggregation._pass_values(accum, finite, seen)
    assert avg["other"] == pytest.approx(2.0)
    assert skipped["other"] == 0
    assert aggregation._not_applicable_count(accum, KEY) == 0.0


def test_the_marker_survives_the_strategy_conversion_into_the_pass_aggregation():
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    rows = [0.2, NA, 0.4, NA, 0.6]
    for v in rows:
        step = MetricsMixin._convert_metrics_to_floats(
            {KEY: v, "val_psnr": torch.tensor(30.0), "val_loss": 1}
        )
        assert isinstance(step[KEY], NotApplicableSample) == isinstance(v, NotApplicableSample)
        aggregation._accumulate_finite_metrics(accum, finite, seen, step, 1)
    avg, skipped = aggregation._pass_values(accum, finite, seen)
    aggregation._apply_monitor_coverage(
        avg,
        KEY,
        finite,
        seen,
        len(rows),
        n_not_applicable=aggregation._not_applicable_count(accum, KEY),
    )
    assert avg[KEY] == pytest.approx(0.4)
    assert avg["val_monitor_samples_not_applicable"] == 2
    assert avg["val_monitor_coverage"] == 1.0
    assert skipped[KEY] == 0
    assert avg["val_psnr"] == pytest.approx(30.0)
