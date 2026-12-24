"""Retirement of the ``adapters.pre_loss_pred`` hook (#1777)."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.adapters import AdaptersConfigSchema


def test_pre_loss_pred_is_refused_with_pointer() -> None:
    with pytest.raises(ValidationError, match=r"adapters\.pre_loss_pred` was removed"):
        AdaptersConfigSchema(pre_loss_pred=[{"name": "magnitude_from_complex"}])


def test_pre_loss_pred_empty_block_is_still_refused() -> None:
    with pytest.raises(ValidationError, match=r"adapters\.pre_loss_pred` was removed"):
        AdaptersConfigSchema.model_validate({"pre_loss_pred": []})


def test_remaining_hooks_load() -> None:
    cfg = AdaptersConfigSchema.model_validate(
        {"pre_model": [{"name": "slice_3d_to_2d"}], "pre_loss_target": []}
    )
    assert [hook for hook, _ in cfg.all_steps()] == ["pre_model"]
    assert not cfg.is_empty()


def test_pre_metric_steps_are_refused_until_a_metric_path_applies_them() -> None:
    with pytest.raises(ValidationError, match=r"adapters\.pre_metric"):
        AdaptersConfigSchema(pre_metric=[{"name": "magnitude_from_complex"}])


def test_an_empty_pre_metric_list_loads() -> None:
    assert AdaptersConfigSchema(pre_metric=[]).is_empty()
