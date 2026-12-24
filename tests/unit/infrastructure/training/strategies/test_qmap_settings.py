"""The one reader of ``training.calibrated_qmap`` and the refusal under another strategy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.training.calibrated_qmap import CalibratedQMapConfigSchema
from spectramr.infrastructure.training.strategies.qmap_settings import (
    refuse_calibrated_qmap_without_its_strategy,
    resolve_calibrated_qmap,
)

BLOCK = {"gain_mode": "projected", "contrast_dropout": 0.3}


def _config(model_kwargs: dict | None = None, block: dict | None = None) -> SimpleNamespace:
    qmap = None if block is None else CalibratedQMapConfigSchema(**block)
    return SimpleNamespace(
        model=SimpleNamespace(model_kwargs=dict(model_kwargs or {})),
        training=SimpleNamespace(calibrated_qmap=qmap),
    )


def test_the_block_is_read() -> None:
    assert resolve_calibrated_qmap(_config({"depth": 2}, BLOCK)) == CalibratedQMapConfigSchema(
        **BLOCK
    )


def test_the_legacy_placement_is_not_read() -> None:
    with pytest.raises(ValueError, match=r"requires a training\.calibrated_qmap block"):
        resolve_calibrated_qmap(_config({**BLOCK, "depth": 2}))


def test_the_block_is_refused_under_another_strategy() -> None:
    from spectramr.infrastructure.training.strategies.calibrated_qmap_strategy import (
        CalibratedQMapStrategy,
    )

    class _Other:
        pass

    with pytest.raises(ValueError, match="resolves to _Other"):
        refuse_calibrated_qmap_without_its_strategy(_config(block=BLOCK), _Other)
    refuse_calibrated_qmap_without_its_strategy(_config(block=BLOCK), CalibratedQMapStrategy)
    refuse_calibrated_qmap_without_its_strategy(_config(BLOCK), _Other)  # misplaced_model_kwargs
