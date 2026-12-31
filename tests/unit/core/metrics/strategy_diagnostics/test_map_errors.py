"""Each value equals the inline formula of the multi-parameter and course strategies."""

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.models.losses.elementary import shared_loss

CPU = torch.device("cpu")


def _maps(seed: int, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_masked_map_error_is_the_channel_mean_then_the_weighted_mean() -> None:
    a, b = _maps(0, 2, 4, 8, 8), _maps(1, 2, 4, 8, 8)
    mask = (_maps(2, 2, 1, 8, 8) > 0).float()
    old = (a - b).abs().mean(1, keepdim=True)
    error = shared_metric("channel_mean_absolute_error", CPU)(a, b)
    assert torch.equal(error, old)
    masked = shared_loss("weighted_residual_mean")(error, mask)
    assert torch.equal(masked, (old * mask).sum() / mask.sum().clamp_min(1.0))


def test_z_score_matches_the_inline_formula() -> None:
    a, b = _maps(0, 2, 1, 8, 8), _maps(1, 2, 1, 8, 8)
    std = _maps(2, 2, 1, 8, 8).abs() + 0.1
    old = (a - b).abs()
    old = old / std
    assert torch.equal(shared_metric("absolute_z_score", CPU)(a, b, std=std), old)


def test_weighted_multi_map_error_matches_the_inline_formula() -> None:
    pred = [_maps(i, 3, 1, 8, 8) for i in range(3)]
    truth = [_maps(10 + i, 3, 1, 8, 8) for i in range(3)]
    weight = (_maps(20, 3, 1, 8, 8) > 0).float() * 2.0
    total = weight.sum((1, 2, 3)).clamp_min(1.0)
    old = sum(((p - t).abs() * weight).sum((1, 2, 3)) for p, t in zip(pred, truth, strict=True)) / (
        3 * total
    )
    new = shared_metric("weighted_multi_map_error", CPU)(pred, truth, weight=weight)
    assert torch.equal(new, old)


def test_channelwise_relative_error_and_a_zero_reference() -> None:
    a, b = _maps(0, 2, 3, 8, 8), _maps(1, 2, 3, 8, 8)
    old = (a - b).flatten(2).norm(dim=2) / b.flatten(2).norm(dim=2).clamp_min(1e-12)
    metric = shared_metric("channelwise_relative_l2_error", CPU)
    assert torch.equal(metric(a, b), old)
    assert float(metric(torch.zeros_like(b), torch.zeros_like(b)).sum()) == 0.0
