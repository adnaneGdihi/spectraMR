"""The change metrics as functions of their sums, and their pooling over a pass."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.change_sensitivity import (
    CHANGE_METRICS,
    CHANGE_RULES,
    Z95,
    change_sum_columns,
)
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.pooled_ratio import pool_ratio_columns

SUMS = {"n": 4.0, "g": 2.0, "gg": 1.0, "d": 0.0, "dd": 4.0, "z": 0.0, "zz": 4.0}


def _value(name: str, sums: dict) -> float:
    return float(CHANGE_METRICS[name]()(torch.zeros(1), context=MetricContext(change_sums=sums)))


def test_halving_the_output_leaves_the_detectable_change_alone() -> None:
    """Gain correction: an estimator scaled by 1/2 is neither better nor worse."""
    half = {**SUMS, "g": 1.0, "dd": 1.0, "zz": 1.0}
    assert _value("change_mdc", SUMS) == pytest.approx(Z95 * 1.0 / 0.5)
    assert _value("change_mdc", half) == pytest.approx(_value("change_mdc", SUMS))
    assert _value("change_efficiency", half) == pytest.approx(_value("change_efficiency", SUMS))


def test_no_blob_and_no_gain_read_nan() -> None:
    assert math.isnan(_value("change_mdc", {**SUMS, "g": 0.0}))
    assert math.isnan(_value("change_gain", dict.fromkeys(SUMS, 0.0)))


def test_the_pass_value_pools_the_sums() -> None:
    """Two batches of unequal size pool as one batch holding both."""
    other = {"n": 12.0, "g": 9.0, "gg": 7.0, "d": 3.0, "dd": 5.0, "z": 1.0, "zz": 6.0}
    names = ("change_mdc", "change_gain", "change_efficiency")
    rows = [change_sum_columns(names, s, k) for s, k in ((SUMS, 1), (other, 3))]
    pooled = {f"val_{k}": (rows[0][k] + 3 * rows[1][k]) / 4 for k in rows[0]}
    pooled.update({f"val_{n}": -1.0 for n in names})
    pool_ratio_columns(pooled)
    both = {k: SUMS[k] + other[k] for k in SUMS}
    for name in names:
        assert pooled[f"val_{name}"] == pytest.approx(CHANGE_RULES[name][1](both), rel=1e-6)


def test_missing_sums_raise() -> None:
    with pytest.raises(ValueError, match="change_sums"):
        CHANGE_METRICS["change_gain"]()(torch.zeros(1), context=MetricContext())
    with pytest.raises(ValueError, match="did not measure"):
        _value("pair_error", SUMS)
