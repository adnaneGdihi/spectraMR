"""``data/normalization/image_spec.py``: one decision on image normalization."""

from __future__ import annotations

import pytest

from spectramr.data.normalization.image_spec import resolve_image_normalization
from spectramr.data.normalization.strategy import NormalizationStrategy


def _resolve(**kw):
    base = {"normalization_type": "percentile", "dataset_type": "universal",
            "normalization_kwargs": None, "kspace_normalization_enabled": False,
            "coil_processing_mode": None}  # fmt: skip
    return resolve_image_normalization(**(base | kw))


def test_k_space_normalization_takes_precedence():
    assert _resolve(kspace_normalization_enabled=True) is None


def test_a_declared_strategy_resolves_with_its_source():
    spec = _resolve()
    assert spec is not None and spec.config.strategy is NormalizationStrategy.PERCENTILE
    assert spec.source


def test_an_unimplemented_type_raises():
    with pytest.raises(ValueError):
        _resolve(normalization_type="scalar")


def test_a_minmax_kwarg_no_stage_reads_raises() -> None:
    from spectramr.data.normalization.image_spec import ImageNormalizationSpec

    with pytest.raises(ValueError, match="read by no 'minmax' stage"):
        ImageNormalizationSpec.from_declared("minmax", "nifti", {"clamp": True})
    ImageNormalizationSpec.from_declared("minmax", "nifti", {"out_range": (-1.0, 1.0)})


@pytest.mark.parametrize(
    ("kind", "key"),
    [("none", "percentile"), ("standard", "clamp"), ("percentile", "gamma")],
)
def test_a_set_option_the_mode_does_not_read_raises_by_name(kind: str, key: str) -> None:
    with pytest.raises(ValueError, match=f"'{key}'"):
        _resolve(normalization_type=kind, normalization_kwargs={key: 1.0})


@pytest.mark.parametrize("kind", ["none", "percentile", "robust_percentile"])
def test_the_coil_fallback_is_not_an_ignored_option(kind: str) -> None:
    _resolve(normalization_type=kind, normalization_kwargs={"num_virtual_coils": 4})
