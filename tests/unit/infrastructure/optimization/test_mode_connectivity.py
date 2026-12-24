"""SPEC-LIFECYCLE-001 C4: the barrier definition."""

import pytest
import torch
from torch import nn

from spectramr.infrastructure.optimization.mode_connectivity import (
    BarrierRefusedError,
    BarrierResult,
    linear_mode_barrier,
)


def _scalar(w: float) -> nn.Linear:
    layer = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(w)
    return layer


def test_the_result_is_frozen_and_the_refusal_is_a_value_error():
    result = BarrierResult(barrier=0.0, relative=0.0, curve=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        result.barrier = 1.0  # type: ignore[misc]
    assert issubclass(BarrierRefusedError, ValueError)


def test_a_loss_bump_between_the_endpoints_is_the_barrier():
    evaluate = lambda m: {"loss": -((m.weight.item() - 1.0) ** 2)}  # noqa: E731  L = -1, 0, -1
    got = linear_mode_barrier(
        _scalar(0.0), _scalar(2.0), evaluate, metric="loss", mode="min", grid=3
    )
    assert got.curve == pytest.approx((-1.0, 0.0, -1.0))
    assert got.barrier == pytest.approx(1.0)


def test_a_higher_is_better_metric_is_negated_before_the_barrier():
    evaluate = lambda m: {"acc": (m.weight.item() - 1.0) ** 2}  # noqa: E731  acc dips in the middle
    got = linear_mode_barrier(
        _scalar(0.0), _scalar(2.0), evaluate, metric="acc", mode="max", grid=3
    )
    assert got.barrier == pytest.approx(1.0)
