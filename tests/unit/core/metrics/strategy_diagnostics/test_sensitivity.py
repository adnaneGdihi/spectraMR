"""Each value equals the inline formula the strategies used."""

import pytest
import torch

from spectramr.core.metrics.meta_evaluation.metric_adapter import build_safe_metric_set
from spectramr.core.metrics.registry import MetricsRegistry, shared_metric

CPU = torch.device("cpu")


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return torch.randn(2, 1, 8, 8, generator=g), torch.randn(2, 1, 8, 8, generator=g)


def test_relative_output_change_matches_the_inline_formula() -> None:
    o1, o2 = _pair()
    old = (o1 - o2).abs().mean() / o1.abs().mean().clamp_min(1e-8)
    assert torch.equal(shared_metric("relative_output_change", CPU)(o2, o1), old)
    zero = torch.zeros(1, 1, 4, 4)
    assert float(shared_metric("relative_output_change", CPU)(zero, zero)) == 0.0


def test_symmetric_change_matches_the_inline_formula() -> None:
    hi, lo = _pair()
    old = (hi - lo).abs().mean() / (0.5 * (hi.abs().mean() + lo.abs().mean()) + 1e-8)
    assert torch.equal(shared_metric("symmetric_relative_output_change", CPU)(hi, lo), old)


def test_sensitivity_floor_is_delta_minus_the_two_errors() -> None:
    fake, target = _pair()
    source, identity = fake * 0.5, target * 0.25
    mae = shared_metric("mae", CPU)
    old = mae(target, source) - mae(fake, target) - mae(identity, source)
    new = shared_metric("conditioning_sensitivity_lower_bound", CPU)(
        fake, target, source=source, identity=identity
    )
    assert torch.equal(new, old)
    assert MetricsRegistry.is_strategy_only("conditioning_sensitivity_lower_bound")


def test_meta_evaluation_refuses_a_strategy_only_name() -> None:
    with pytest.raises(ValueError, match="strategy-only"):
        build_safe_metric_set(["relative_output_change"])
