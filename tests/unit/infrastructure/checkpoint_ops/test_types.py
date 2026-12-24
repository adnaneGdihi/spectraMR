"""SPEC-LIFECYCLE-001 X3: OperationContext / OperationResult / Protocol shape (green)."""

import dataclasses

import pytest
from pydantic import BaseModel

from spectramr.infrastructure.checkpoint_ops.types import (
    CheckpointOperation,
    OperationContext,
    OperationResult,
)


class _Rep(BaseModel):
    pass


def test_context_and_result_are_frozen_and_load_weights_is_callable():
    seen = []
    ctx = OperationContext([{}], _Rep(), {}, "cpu", None, lambda i, p: seen.append((i, p)))
    ctx.load_weights(0, "ema")
    assert seen == [(0, "ema")] and ctx.model is None and ctx.source_paths == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.device = "cuda"  # type: ignore[misc]
    res = OperationResult({}, _Rep())
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.state = {}  # type: ignore[misc]


def test_protocol_declares_run_taking_one_context():
    assert "run" in CheckpointOperation.__dict__
