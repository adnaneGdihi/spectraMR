"""Tests for the NRMetricConfig schema (spectramr.config.schemas.nr_metrics)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.config.schemas.nr_metrics import NRMetricConfig


def test_defaults() -> None:
    assert NRMetricConfig().enabled_metrics == ()


def test_research_mode_default_true() -> None:
    # The battery is validation-pending: research_mode defaults to True so a
    # config self-describes that these metrics are offline-only.
    assert NRMetricConfig().research_mode is True
    assert NRMetricConfig(research_mode=False).research_mode is False


def test_frozen_and_extra_forbid() -> None:
    with pytest.raises(ValidationError):
        NRMetricConfig(not_a_field=1)  # type: ignore[call-arg]
    cfg = NRMetricConfig()
    with pytest.raises(ValidationError):
        cfg.research_mode = False  # ty: ignore[invalid-assignment]


def test_composed_into_metrics_schema() -> None:
    m = MetricsConfigSchema(nr=NRMetricConfig(enabled_metrics=("ndcr", "hfrw")))
    assert m.nr.enabled_metrics == ("ndcr", "hfrw")
    # default factory present when omitted
    assert MetricsConfigSchema().nr.enabled_metrics == ()


@pytest.mark.parametrize("key", ["gri_target", "enable_prior_geometry", "prior_ckpt"])
def test_unread_tunable_is_refused(key: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NRMetricConfig.model_validate({key: None})
