"""Each registered regulariser equals the inline formula it replaced, value and gradient."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import spectramr.models.losses.strategy_regularizers  # noqa: F401  (registers)
from spectramr.models.losses.elementary import shared_loss


def _leaf(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).requires_grad_()


def _same(inline, routed, *leaves) -> None:
    a, b = inline(), routed()
    assert torch.equal(a, b)
    for x, y in zip(torch.autograd.grad(a, leaves), torch.autograd.grad(b, leaves), strict=True):
        assert torch.equal(x, y)


def _isotropy(x: torch.Tensor, tp: int) -> torch.Tensor:
    gz = x.diff(dim=tp).abs().mean()
    gh, gw = (x.diff(dim=d).abs().mean() for d in (2, 3, 4) if d != tp)
    return (gz - 0.5 * (gh + gw)).pow(2)


def test_one_sided_hinge_tensor_and_scalar_targets() -> None:
    p, hi = _leaf(2, 1, 9, 9), _leaf(2, 1, 9, 9, seed=1)
    loss = shared_loss("one_sided_hinge")
    _same(lambda: torch.mean(F.relu(p - hi)), lambda: loss(p, hi), p, hi)
    s = _leaf(3)
    _same(lambda: F.relu(s.norm() - 0.5), lambda: loss(s.norm(), 0.5), s)
    _same(lambda: torch.relu(s.sum()), lambda: loss(s.sum()), s)


def test_mean_nuclear_norm() -> None:
    s = _leaf(7)
    loss = shared_loss("mean_nuclear_norm")
    _same(lambda: s.sum() / 6, lambda: loss(s.sum(), n_frames=6), s)


@pytest.mark.parametrize("tp", [2, 3, 4])
def test_through_plane_isotropy(tp: int) -> None:
    x = _leaf(2, 1, 5, 6, 7)
    loss = shared_loss("through_plane_isotropy")
    _same(lambda: _isotropy(x, tp), lambda: loss(x, tp_dim=tp), x)


def test_through_plane_isotropy_requires_5d() -> None:
    with pytest.raises(ValueError, match="5-D"):
        shared_loss("through_plane_isotropy")(torch.zeros(1, 1, 8, 8))


def test_temporal_difference_energy() -> None:
    x = _leaf(33, 2)
    loss = shared_loss("temporal_difference_energy")
    _same(lambda: (x[1:] - x[:-1]).pow(2).mean(), lambda: loss(x), x)
    _same(lambda: x.diff(dim=0).pow(2).mean(), lambda: loss(x), x)


def test_second_difference_energy() -> None:
    x = _leaf(17)
    loss = shared_loss("second_difference_energy")
    _same(lambda: (x.diff().diff()).pow(2).mean(), lambda: loss(x), x)


def test_masked_l1_divides_by_the_weight_sum():
    from spectramr.models.losses.registry import LossRegistry, create_loss

    pred, target = torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4)
    weights = (torch.rand(2, 1, 4, 4) > 0.5).float()
    expected = (weights * (pred - target).abs()).sum() / weights.sum()
    torch.testing.assert_close(create_loss("masked_l1")(pred, target, weights=weights), expected)
    assert LossRegistry.is_strategy_only("masked_l1")


def test_plain_kl_is_shareable():
    assert not list(shared_loss("kl").buffers())
