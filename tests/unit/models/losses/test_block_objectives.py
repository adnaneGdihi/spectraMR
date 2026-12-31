"""The block likelihoods against the distributions of torch, and what is unknown."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Categorical, Independent, Laplace, MixtureSameFamily, Normal

from spectramr.models.losses.block_objectives import (
    LaplaceLikelihoodLoss,
    MaskedBCEWithLogitsLoss,
    MixtureLikelihoodLoss,
)


def test_the_laplace_likelihood_is_that_of_torch():
    mean, log_scale, target = torch.randn(3, 4, 5)
    found = LaplaceLikelihoodLoss()(mean, log_scale, target, torch.ones(1, 1))
    truth = -Laplace(mean, log_scale.exp()).log_prob(target).mean() - math.log(2.0)
    torch.testing.assert_close(found, truth)


def test_the_mixture_likelihood_is_that_of_torch_per_number():
    logits, mean, log_std = torch.randn(4, 3), torch.randn(4, 3, 5), torch.randn(4, 3, 5)
    target = torch.randn(4, 5)
    parts = Independent(Normal(mean, log_std.exp()), 1)
    truth = -MixtureSameFamily(Categorical(logits=logits), parts).log_prob(target).mean() / 5
    found = MixtureLikelihoodLoss()(logits, mean, log_std, target, torch.ones(4, 5))
    torch.testing.assert_close(found, truth)


@pytest.mark.parametrize("name", ["laplace", "mixture", "presence"])
def test_an_unknown_value_is_not_graded(name):
    known = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    target = torch.rand(2, 2)
    wild = target + 1e3 * (1 - known)
    a = torch.randn(2, 2, requires_grad=True)
    if name == "laplace":
        loss = [LaplaceLikelihoodLoss()(a, a, t, known) for t in (target, wild)]
    elif name == "mixture":
        one = a.unsqueeze(1)
        loss = [MixtureLikelihoodLoss()(a[:, :1], one, one, t, known) for t in (target, wild)]
    else:
        loss = [MaskedBCEWithLogitsLoss()(a, t.clamp(0, 1), known) for t in (target, wild)]
    assert loss[0] == loss[1]
    loss[0].backward()
    assert (a.grad[1] == 0).all() and torch.isfinite(a.grad).all()


def test_nothing_known_costs_nothing():
    zero = torch.zeros(2, 3)
    assert LaplaceLikelihoodLoss()(zero + 1, zero, zero, zero) == 0
    assert (
        MixtureLikelihoodLoss()(zero, zero[:, None].expand(2, 3, 3), zero[:, None], zero, zero) == 0
    )
