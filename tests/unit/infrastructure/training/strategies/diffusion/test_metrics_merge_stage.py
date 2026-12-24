"""The merge stage's zero-filled delta keeps a not-applicable marker."""

from __future__ import annotations

from unittest.mock import MagicMock

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.infrastructure.training.strategies.diffusion import metrics_merge_stage


def test_a_not_applicable_score_gives_a_not_applicable_zero_filled_delta(monkeypatch) -> None:
    monkeypatch.setattr(metrics_merge_stage, "physical_unit_slice_range_kwargs", lambda _t: {})
    ctx = MagicMock()
    ctx._reference = None
    ctx.is_cold_diffusion = False
    ctx.measurement_aware = {}
    ctx.ensemble_std = None
    ctx.metrics = {}
    ctx.zf_metrics = {"bias_squared": 2.0, "mse": 0.5}
    ctx.metric_views.compute.return_value = {
        "bias_squared": NotApplicableSample("no_anatomy_under_the_coil_maps"),
        "mse": 1.0,
    }
    metrics_merge_stage.merge_and_report(MagicMock(), ctx)
    assert isinstance(ctx.metrics["val_zf_delta_bias_squared"], NotApplicableSample)
    assert isinstance(ctx.metrics["val_bias_squared"], NotApplicableSample)
    assert ctx.metrics["val_zf_delta_mse"] == 0.5
