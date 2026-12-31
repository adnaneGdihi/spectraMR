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


def test_as_stored_overrides_the_paired_nifti_legacy_default():
    from spectramr.data.normalization.image_spec import ImageNormalizationSpec

    assert ImageNormalizationSpec.from_declared("none", "nifti_paired").enabled
    spec = ImageNormalizationSpec.from_declared("as_stored", "nifti_paired")
    assert (spec.enabled, spec.source) == (False, "declared_as_stored")
