"""Posterior direction head with one-layer children built from its nodes."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.posterior_direction_head import (
    LOSS_KEY,
    PosteriorDirectionHead,
    cross_capture,
)
from tests.utils.tiny_children import register_tiny


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def _head(rank: int, channels: int = 2) -> PosteriorDirectionHead:
    """A head whose mean network is zeroed, so the residuals are the repetitions."""
    torch.manual_seed(0)
    head = PosteriorDirectionHead(
        channels,
        channels,
        rank=rank,
        mean={"type": "_tiny_strict"},
        direction={"type": "_tiny_strict"},
    )
    with torch.no_grad():
        head.mean_net.conv.weight.zero_()
        head.mean_net.conv.bias.zero_()
    return head


def _randn(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_cross_products_read_the_planted_variance_and_ignore_the_noise():
    """Planted: error s * v shared by both residuals, independent unit noise on each."""
    trials, n = 4000, 32
    v = torch.zeros(n, dtype=torch.complex64)
    v[3] = 1.0
    other = torch.zeros(n, dtype=torch.complex64)
    other[7] = 1.0
    s = 2.0 * _randn(trials, 1, seed=1)
    noise = [
        torch.complex(_randn(trials, n, seed=k), _randn(trials, n, seed=k + 10)) for k in (2, 3)
    ]
    second, third = s * v + noise[0], s * v + noise[1]
    basis = torch.stack([v, other], dim=1).expand(trials, n, 2)
    captured, total = cross_capture(basis, second, third)
    assert captured[:, 0].mean().item() == pytest.approx(4.0, rel=0.1)
    assert abs(captured[:, 1].mean().item()) < 0.15
    assert total.mean().item() == pytest.approx(4.0, abs=0.6)


def test_the_basis_is_orthonormal_and_reads_only_the_input():
    head, x = _head(rank=3), _randn(2, 2, 4, 4, seed=4)
    q = head.basis(x)
    gram = torch.einsum("bnr,bns->brs", q.conj(), q)
    assert torch.allclose(gram, torch.eye(3, dtype=gram.dtype).expand(2, 3, 3), atol=1e-5)


def test_a_full_rank_basis_captures_the_total():
    head = _head(rank=4).eval()  # one complex coil on 2 x 2: four coefficients
    x, second, third = (_randn(3, 2, 2, 2, seed=k) for k in (5, 6, 7))
    report = head.direction_report(x, second, third)
    assert report["val_rep_direction_captured"] == pytest.approx(
        report["val_rep_direction_total"], rel=1e-4
    )


def test_training_stamps_a_loss_that_reaches_only_the_direction_network():
    head, x = _head(rank=2).train(), _randn(2, 2, 4, 4, seed=8)
    assert not head.mean_net.training
    out = head(x, repetition_pair=_randn(2, 4, 4, 4, seed=9))
    assert out.shape == x.shape
    head.auxiliary_losses()[LOSS_KEY].backward()
    assert head.direction_net.conv.weight.grad.abs().sum() > 0
    assert head.mean_net.conv.weight.grad is None


def test_eval_returns_the_mean_and_stamps_nothing():
    head, x = _head(rank=2).eval(), _randn(2, 2, 4, 4, seed=8)
    assert torch.equal(head(x), torch.zeros_like(x))
    assert head.auxiliary_losses() == {}


def test_training_without_the_pair_and_bad_shapes_raise():
    head, x = _head(rank=2).train(), _randn(2, 2, 4, 4, seed=8)
    with pytest.raises(ValueError, match="direction_pair"):
        head(x)
    with pytest.raises(ValueError, match="equal out_channels"):
        PosteriorDirectionHead(8, 4)
    with pytest.raises(ValueError, match="rank"):
        PosteriorDirectionHead(8, 8, rank=0)


def test_the_children_are_built_to_the_forced_widths():
    head = PosteriorDirectionHead(
        8, 8, rank=3, mean={"type": "_tiny_strict"}, direction={"type": "_tiny_loose"}
    )
    assert (head.mean_net.conv.in_channels, head.mean_net.conv.out_channels) == (8, 8)
    assert (head.direction_net.conv.in_channels, head.direction_net.conv.out_channels) == (8, 24)


def test_the_head_refuses_forced_keys_and_unknown_types_in_either_node():
    for slot in ("mean", "direction"):
        node = {"type": "_tiny_loose", "params": {"out_channels": 3}}
        with pytest.raises(ValueError, match=rf"{slot}\.params\.out_channels is set by the parent"):
            PosteriorDirectionHead(8, 8, **{slot: node})
        with pytest.raises(ValueError, match="not a registered model"):
            PosteriorDirectionHead(8, 8, **{slot: {"type": "_nope"}})
