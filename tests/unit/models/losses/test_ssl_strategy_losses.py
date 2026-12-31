"""Each registered SSL objective equals the inline formula it replaced, value and gradient."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import spectramr.models.losses.ssl_strategy_losses  # noqa: F401  (registers)
from spectramr.models.losses.elementary import shared_loss


def _leaf(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).requires_grad_()


def test_vicreg_variance_hinge() -> None:
    z = _leaf(8, 5)
    a = torch.mean(torch.clamp(1.0 - z.std(dim=0), min=0.0) ** 2)
    b = shared_loss("vicreg_variance_hinge")(z, gamma=1.0)
    assert torch.equal(a, b)
    assert torch.equal(torch.autograd.grad(a, z)[0], torch.autograd.grad(b, z)[0])


@pytest.mark.parametrize("n_local", [0, 3])
def test_dino_centred_cross_entropy(n_local: int) -> None:
    n_global, batch, k = 2, 4, 11
    s = _leaf((n_global + n_local) * batch, k)
    t = _leaf(n_global * batch, k, seed=1).detach()
    center = _leaf(k, seed=2).detach()

    t_prob = F.softmax((t - center) / 0.04, dim=-1).view(n_global, batch, -1)
    s_logp = F.log_softmax(s / 0.1, dim=-1).view(n_global + n_local, batch, -1)
    cross = -torch.einsum("qbk,vbk->qv", t_prob, s_logp) / batch
    pairs = torch.ones_like(cross)
    pairs[:, :n_global] -= torch.eye(n_global)
    a = (cross * pairs).sum() / pairs.sum()

    b = shared_loss("dino_centred_cross_entropy")(
        s, t, center=center, teacher_temperature=0.04, student_temperature=0.1, n_global=n_global
    )
    assert torch.equal(a, b)
    assert torch.equal(torch.autograd.grad(a, s)[0], torch.autograd.grad(b, s)[0])
