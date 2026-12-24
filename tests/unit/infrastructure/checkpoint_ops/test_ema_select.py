"""SPEC-LIFECYCLE-001 C1: ``ema_select`` releases the raw generator or its EMA shadow, whichever scores better."""

import pytest
from pydantic import ValidationError

from spectramr.infrastructure.checkpoint_ops import ema_select as p
from spectramr.infrastructure.checkpointing.restore import CheckpointPartMissingError


def test_schemas_are_frozen_and_forbid_extras():
    cfg = p.EmaSelectSchema(selection=p.SelectionSchema(metric="psnr"))
    with pytest.raises(ValidationError):
        cfg.selection = None  # type: ignore[misc]
    with pytest.raises(ValidationError):
        p.SelectionSchema(metric="psnr", extra=1)  # type: ignore[call-arg]


def test_a_source_without_an_ema_part_is_refused():
    from ._consolidation_support import context, mlp, run_state

    cfg = p.EmaSelectSchema(selection=p.SelectionSchema(metric="mse"))
    with pytest.raises(CheckpointPartMissingError, match="ema"):
        p.EmaSelect().run(context([run_state(mlp(0))], cfg, {"val": []}, mlp(1)))


def _ema_ctx(*, ema_is_better: bool, metric: str, shadow_updated: bool = True):
    from spectramr.config.schemas.checkpoint_ops.consolidation import (
        EmaSelectSchema,
        SelectionSchema,
    )

    from ._consolidation_support import batches, context, fit, mlp, run_state

    good = fit(mlp(0), 300, lr=1e-2, data_seed=0)
    bad = mlp(1)
    raw, ema = (bad, good) if ema_is_better else (good, bad)
    if not shadow_updated:
        ema = raw
    cfg = EmaSelectSchema(selection=SelectionSchema(metric=metric))
    return context([run_state(raw, ema=ema)], cfg, {"val": batches()}, mlp(2))


def test_the_better_candidate_wins_in_the_metrics_own_mode():
    from spectramr.core.metrics.metric_directions import METRIC_HIGHER_IS_BETTER

    result = p.EmaSelect().run(_ema_ctx(ema_is_better=True, metric="psnr"))
    assert METRIC_HIGHER_IS_BETTER["psnr"] and result.report.mode == "max"
    assert result.report.winner == "ema"


def test_a_worse_ema_loses_to_raw():
    result = p.EmaSelect().run(_ema_ctx(ema_is_better=False, metric="mse"))
    assert result.report.winner == "generator"
    assert result.report.scores["generator"] < result.report.scores["ema"]


def test_the_selection_is_recorded_in_released_part():
    result = p.EmaSelect().run(_ema_ctx(ema_is_better=True, metric="mse"))
    lifecycle = result.state["meta"]["manifest"]["lifecycle"]
    assert lifecycle["released_part"] == "ema" and lifecycle["shadow_dtype"] == "torch.float32"


def test_equal_raw_and_ema_checksums_are_refused():
    with pytest.raises(p.ShadowNeverUpdatedError):
        p.EmaSelect().run(_ema_ctx(ema_is_better=True, metric="mse", shadow_updated=False))


def test_an_unknown_metric_raises():
    with pytest.raises(Exception, match="no_such_metric"):
        p.EmaSelect().run(_ema_ctx(ema_is_better=True, metric="no_such_metric"))


def test_the_source_state_is_not_mutated():
    ctx = _ema_ctx(ema_is_better=True, metric="mse")
    before = {k: v.clone() for k, v in ctx.sources[0]["models"]["generator"].items()}
    p.EmaSelect().run(ctx)
    assert all((before[k] == v).all() for k, v in ctx.sources[0]["models"]["generator"].items())
    assert "released_part" not in ctx.sources[0]["meta"]["manifest"]["lifecycle"]


def test_scores_equal_direct_model_scoring_and_the_strategy_forward():
    import dataclasses

    import torch

    from spectramr.core.metrics.registry import get_metric

    from ._consolidation_support import GraphStrategy

    ctx = _ema_ctx(ema_is_better=True, metric="mse")
    ctx.load_weights(0, "ema")
    metric = get_metric("mse")
    with torch.no_grad():
        direct = sum(float(metric(ctx.model(b["input"]), b["target"])) for b in ctx.loaders["val"])
    direct /= len(ctx.loaders["val"])
    assert p._score(ctx, "ema", "mse", None) == pytest.approx(direct, abs=1e-6)
    ctx = dataclasses.replace(ctx, forward=GraphStrategy(ctx.model).forward_tensor)
    assert p._score(ctx, "ema", "mse", None) == pytest.approx(direct, abs=1e-6)
