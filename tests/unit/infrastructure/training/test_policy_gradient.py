"""Returns, advantages and losses of the registered policy-gradient algorithms."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.policy_gradient import (
    POLICY_ALGORITHMS,
    actor_critic_loss,
    masked_log_probs,
)

CFG = SimpleNamespace(gamma=0.9, gae_lambda=1.0, clip=0.2, update_epochs=3)


def _rollout() -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    rewards, values = torch.rand(4, 3, generator=gen), torch.rand(4, 3, generator=gen)
    alive = torch.ones(4, 3)
    alive[2:, 1] = 0.0
    return rewards * alive, values, alive


def test_returns_stop_at_the_end_of_an_episode() -> None:
    rewards, values, alive = _rollout()
    _, returns = POLICY_ALGORITHMS["reinforce"].targets(rewards, values, alive, CFG)
    assert returns[2:, 1].abs().sum() == 0
    assert returns[0, 1] == pytest.approx(float(rewards[0, 1] + 0.9 * rewards[1, 1]))


def test_the_first_ppo_update_is_reinforce() -> None:
    """At ratio 1 and ``gae_lambda`` 1 the two gradients are one."""
    rewards, values, alive = _rollout()
    logits = torch.randn(12, 5, generator=torch.Generator().manual_seed(1))
    actions = torch.arange(12) % 5
    grads = []
    for name in ("reinforce", "ppo"):
        x = logits.clone().requires_grad_(True)
        algorithm = POLICY_ALGORITHMS[name]
        advantage, target = algorithm.targets(rewards, values, alive, CFG)
        log_p, _ = masked_log_probs(x, torch.ones_like(x, dtype=torch.bool))
        taken = log_p.gather(1, actions[:, None])[:, 0]
        surrogate = algorithm.surrogate(taken, taken.detach(), advantage.flatten(), CFG)
        actor_critic_loss(surrogate, values.flatten(), target.flatten(), alive.flatten()).backward()
        assert x.grad is not None
        grads.append(x.grad)
    torch.testing.assert_close(grads[0], grads[1])
    assert float(grads[0].abs().sum()) > 0


def test_the_bandit_looks_one_step() -> None:
    rewards, values, alive = _rollout()
    advantage, target = POLICY_ALGORITHMS["contextual_bandit"].targets(rewards, values, alive, CFG)
    torch.testing.assert_close(target, rewards)
    torch.testing.assert_close(advantage, (rewards - values) * alive)


def test_masked_actions_have_no_probability_and_no_entropy() -> None:
    valid = torch.tensor([[True, False, True], [False, False, True]])
    log_p, entropy = masked_log_probs(torch.zeros(2, 3), valid)
    assert log_p[~valid].isinf().all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(2))
    torch.testing.assert_close(entropy, torch.tensor([2.0, 1.0]).log())
