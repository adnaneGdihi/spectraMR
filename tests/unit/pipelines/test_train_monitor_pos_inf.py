import logging
import math

import pytest
import torch

from spectramr.pipelines.training.validation import aggregation

KEY = "val_guarded_ring_fidelity_mean"


def _pass(rows, as_tensor=False, monitor=KEY):
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for v in rows:
        v = torch.tensor(v) if as_tensor else v
        aggregation._accumulate_finite_metrics(
            accum, finite, seen, {monitor: v, "val_psnr": 30.0}, 1
        )
    avg, _ = aggregation._pass_values(accum, finite, seen)
    aggregation._apply_monitor_pos_inf(avg, monitor, accum)
    aggregation._apply_monitor_coverage(avg, monitor, finite, seen, len(rows))
    return avg


@pytest.mark.parametrize("as_tensor", [False, True])
def test_one_failed_guard_batch_makes_the_pass_unselectable(as_tensor, caplog):
    rows = [math.inf] * 14 + [0.4]
    with caplog.at_level(logging.WARNING, logger=aggregation.logger.name):
        avg = _pass(rows, as_tensor)
    assert avg[KEY] == math.inf
    assert avg["val_psnr"] == pytest.approx(30.0)
    assert any(KEY in r.getMessage() and "14" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("as_tensor", [False, True])
def test_all_finite_is_the_plain_mean(as_tensor):
    avg = _pass([0.2, 0.4, 0.6], as_tensor)
    assert avg[KEY] == pytest.approx(0.4)
    assert avg["val_monitor_coverage"] == 1.0


@pytest.mark.parametrize("as_tensor", [False, True])
def test_a_nan_monitor_batch_makes_the_pass_unselectable(as_tensor, caplog):
    with caplog.at_level(logging.WARNING, logger=aggregation.logger.name):
        avg = _pass([0.4] * 14 + [math.nan], as_tensor)
    assert math.isnan(avg[KEY])
    assert avg["val_monitor_coverage"] == pytest.approx(14 / 15)
    assert avg["val_psnr"] == pytest.approx(30.0)
    assert any(KEY in r.getMessage() and "14 of 15" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("as_tensor", [False, True])
def test_nan_and_pos_inf_in_one_pass_stay_unselectable(as_tensor):
    avg = _pass([math.nan, math.inf, 0.4], as_tensor)
    assert avg[KEY] == math.inf
    assert avg["val_monitor_coverage"] == pytest.approx(1 / 3)


def test_a_non_monitor_column_with_pos_inf_keeps_its_finite_mean():
    accum: dict = {}
    finite: dict = {}
    seen: dict = {}
    for v in (math.inf, 2.0):
        aggregation._accumulate_finite_metrics(accum, finite, seen, {"other": v, KEY: 0.1}, 1)
    avg, _ = aggregation._pass_values(accum, finite, seen)
    aggregation._apply_monitor_pos_inf(avg, KEY, accum)
    assert avg["other"] == pytest.approx(2.0)
    assert avg[KEY] == pytest.approx(0.1)
    assert not any(k.endswith("::pos_inf") for k in avg)
