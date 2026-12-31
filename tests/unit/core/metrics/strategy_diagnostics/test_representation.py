"""Each value equals the inline formula the strategies used."""

import torch

from spectramr.core.metrics.registry import shared_metric

CPU = torch.device("cpu")


def test_top1_of_logits() -> None:
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 3.0]])
    partner = torch.arange(3)
    old = (logits.argmax(dim=1) == partner).float().mean()
    assert torch.equal(shared_metric("logit_top1_accuracy", CPU)(logits, partner), old)


def test_per_latent_kl_matches_the_inline_formula() -> None:
    g = torch.Generator().manual_seed(0)
    mu, logvar = torch.randn(3, 5, 4, 4, generator=g), torch.randn(3, 5, 4, 4, generator=g)
    kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1.0)
    old = kl.transpose(0, 1).flatten(1).mean(dim=1)
    metric = shared_metric("per_latent_gaussian_kl", CPU)
    assert torch.equal(metric(mu, logvar), old)
    zero = torch.zeros(2, 3)
    assert torch.equal(metric(zero, zero), torch.zeros(3))
