"""``data/normalization/strategy.py``: the strategy vocabulary and its config."""

from __future__ import annotations

import pytest

from spectramr.data.normalization.strategy import (
    IMPLEMENTED_NORMALIZATION_TYPES,
    NormalizationConfig,
    NormalizationStrategy,
)


def test_robust_percentile_folds_to_percentile_and_is_not_advertised():
    assert (
        NormalizationStrategy.from_string("robust_percentile") is NormalizationStrategy.PERCENTILE
    )
    assert "robust_percentile" not in IMPLEMENTED_NORMALIZATION_TYPES


def test_an_unknown_strategy_raises():
    with pytest.raises(ValueError):
        NormalizationStrategy.from_string("scalar")


def test_the_config_is_frozen():
    cfg = NormalizationConfig(strategy=NormalizationStrategy.ZSCORE)
    with pytest.raises(AttributeError):
        cfg.eps = 1.0  # type: ignore[misc]
