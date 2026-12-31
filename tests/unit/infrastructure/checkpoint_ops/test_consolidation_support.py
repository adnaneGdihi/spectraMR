"""SPEC-LIFECYCLE-001 C2-C4: the shared steps of the consolidation operations."""

import pytest
import torch

from spectramr.infrastructure.checkpoint_ops import consolidation_support as s
from spectramr.infrastructure.checkpoint_ops.types import OperationContext

from tests.fixtures.golden_compare import assert_same_to_fp32

from ._consolidation_support import GraphStrategy, batches, mlp, pretrained, run_state


def test_ancestry_uses_recorded_parents_and_falls_back_to_the_run_fingerprint():
    assert s.ancestry(run_state(mlp(0), fingerprint="fp")) == ("fp",)
    state = run_state(mlp(0))
    state["meta"]["manifest"]["lifecycle"]["parents"] = []
    with pytest.raises(s.ForeignParentError, match="neither"):
        s.ancestry(state)
    state["meta"]["manifest"]["run"] = {"config_fingerprint": "own"}
    assert s.ancestry(state) == ("own",)


def test_a_nan_score_is_returned_not_raised_and_an_empty_loader_raises():
    nan_model = mlp(0)
    for p in nan_model.parameters():
        p.data.fill_(float("nan"))
    nan = s.score_candidate(
        nan_model, batches(), forward=nan_model, metric="mse", device="cpu", num_batches=2
    )
    assert nan != nan
    empty = mlp(0)
    with pytest.raises(ValueError, match="no batch"):
        s.score_candidate(empty, [], forward=empty, metric="mse", device="cpu", num_batches=None)


def test_mode_follows_the_metric_direction_and_checksums_separate_weights():
    assert (s.mode_of("psnr"), s.mode_of("mse")) == ("max", "min")
    a, b = s.snapshot(mlp(0)), s.snapshot(mlp(1))
    assert s.weights_checksum(a) != s.weights_checksum(b)
    assert all(torch.equal(a[k], s.snapshot(mlp(0))[k]) for k in a)


def test_scoring_through_the_inference_strategy_equals_the_model_forward_bit_for_bit():
    model = pretrained(0)
    direct = s.score_candidate(
        model, batches(), forward=model, metric="mse", device="cpu", num_batches=None
    )
    via = s.score_candidate(
        model, batches(), forward=GraphStrategy(model).forward_tensor, metric="mse", device="cpu", num_batches=None
    )
    assert via == direct
    # Pinned before the forward moved to the strategy; the last bits follow the CPU's kernels.
    assert_same_to_fp32(direct, 0.06216463819146156)


def test_scoring_reports_the_inference_forward():
    assert s.SCORED_BY == "inference_forward"


def test_an_operation_context_without_a_forward_refuses_to_score():
    ctx = OperationContext(
        sources=[], config=None, loaders={}, device="cpu", model=None, load_weights=lambda i, p: None
    )
    with pytest.raises(RuntimeError, match="no forward"):
        s.require_forward(ctx)
