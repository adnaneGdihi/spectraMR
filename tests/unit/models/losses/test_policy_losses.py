"""The registered policy losses equal the strategies' former inline formulas, bit for bit."""

import torch
import torch.nn.functional as F

from spectramr.models.losses import policy_losses  # noqa: F401  (registers)
from spectramr.models.losses.registry import create_loss


def _same(name, inline, inputs, *args):
    a = [x.clone().requires_grad_() for x in inputs]
    b = [x.clone().requires_grad_() for x in inputs]
    got, want = create_loss(name)(*a, *args), inline(*b, *args)
    assert torch.equal(got, want)
    got.sum().backward()
    want.sum().backward()
    for x, y in zip(a, b, strict=True):
        assert (x.grad is None) == (y.grad is None)
        assert x.grad is None or torch.equal(x.grad, y.grad)


def _rand(*shape, seed):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


def test_sampling_density_penalty():
    _same(
        "sampling_density_penalty", lambda r, t: (r - t).pow(2), [_rand(1, seed=1).squeeze()], 0.25
    )


def test_gated_entropy_bonus():
    _same(
        "gated_entropy_bonus",
        lambda on, s, p: (on + s * p).sum(-1).mean(),
        [_rand(4, 3, seed=i) for i in range(3)],
    )


def test_ppo_clipped_surrogate():
    def inline(lp, old, adv, clip):
        ratio = (lp - old).exp()
        return torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)

    _same("ppo_clipped_surrogate", inline, [_rand(32, seed=i) - 0.5 for i in range(3)], 0.2)


def test_actor_critic_unweighted():
    _same(
        "actor_critic",
        lambda s, v, t: -s.mean() + 0.5 * F.mse_loss(v, t),
        [_rand(8, seed=i) for i in range(3)],
    )


def test_actor_critic_weighted():
    def inline(s, v, t, w, c):
        error = (v - t).square()
        count = w.sum().clamp_min(1.0)
        return (c * (error * w).sum() - (s * w).sum()) / count

    weight = (_rand(8, seed=9) > 0.4).float()
    _same("actor_critic", inline, [_rand(8, seed=i) for i in range(3)] + [weight], 0.7)
