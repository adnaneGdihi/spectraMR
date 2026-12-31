"""Policy-gradient losses, the one owner for every strategy that trains a policy.

An algorithm is registered as how it turns a rollout into ``(advantage, value target)`` and how
it weighs an action's log probability. Rollouts are ``[T, B]``; ``alive`` is 1 where the episode
had not ended.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from spectramr.models.losses.elementary import shared_loss

__all__ = [
    "POLICY_ALGORITHMS",
    "PolicyAlgorithm",
    "actor_critic_loss",
    "gae",
    "masked_log_probs",
    "register_policy_algorithm",
    "returns_to_go",
]


class PolicyAlgorithm(NamedTuple):
    #: ``(rewards, values, alive, cfg) -> (advantage, value target)``.
    targets: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    #: ``(log_p, old_log_p, advantage, cfg) -> term to be maximised``.
    surrogate: Callable[..., torch.Tensor]
    #: ``cfg -> updates per rollout``.
    epochs: Callable[[Any], int]


POLICY_ALGORITHMS: dict[str, PolicyAlgorithm] = {}


def register_policy_algorithm(
    name: str, *, surrogate: Callable | None = None, epochs: Callable[[Any], int] = lambda _: 1
) -> Callable[[Callable], Callable]:
    def add(targets: Callable) -> Callable:
        if name in POLICY_ALGORITHMS:
            raise ValueError(f"policy algorithm {name!r} is registered twice")
        POLICY_ALGORITHMS[name] = PolicyAlgorithm(targets, surrogate or _score, epochs)
        return targets

    return add


def returns_to_go(rewards: torch.Tensor, gamma: float, alive: torch.Tensor) -> torch.Tensor:
    out, running = torch.zeros_like(rewards), torch.zeros_like(rewards[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        running = (rewards[t] + gamma * running) * alive[t]
        out[t] = running
    return out


def gae(
    rewards: torch.Tensor, values: torch.Tensor, alive: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Generalised advantage estimate; the value after an episode's last step is 0."""
    out, running = torch.zeros_like(rewards), torch.zeros_like(rewards[0])
    after = torch.zeros_like(rewards[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        delta = rewards[t] + gamma * after - values[t]
        running = (delta + gamma * lam * running) * alive[t]
        out[t] = running
        after = values[t] * alive[t]
    return out


def _score(
    log_p: torch.Tensor, old: torch.Tensor, advantage: torch.Tensor, cfg: Any
) -> torch.Tensor:
    return advantage * log_p


def _clipped(
    log_p: torch.Tensor, old: torch.Tensor, advantage: torch.Tensor, cfg: Any
) -> torch.Tensor:
    return shared_loss("ppo_clipped_surrogate")(log_p, old, advantage, cfg.clip)


@register_policy_algorithm("contextual_bandit")
def bandit_targets(rewards, values, alive, cfg):
    return (rewards - values) * alive, rewards


@register_policy_algorithm("reinforce")
def reinforce_targets(rewards, values, alive, cfg):
    returns = returns_to_go(rewards, cfg.gamma, alive)
    return (returns - values) * alive, returns


@register_policy_algorithm("ppo", surrogate=_clipped, epochs=lambda cfg: cfg.update_epochs)
def ppo_targets(rewards, values, alive, cfg):
    advantage = gae(rewards, values, alive, cfg.gamma, cfg.gae_lambda)
    return advantage, (advantage + values) * alive


def normalised(advantage: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    """Mean 0 and variance 1 over the steps of patients still scanned."""
    count = alive.sum().clamp_min(1.0)
    mean = (advantage * alive).sum() / count
    var = ((advantage - mean).square() * alive).sum() / count
    return (advantage - mean) * alive / (var.sqrt() + 1e-6)


def actor_critic_loss(
    surrogate: torch.Tensor,
    value: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    value_coef: float = 0.5,
) -> torch.Tensor:
    """``-mean(surrogate) + value_coef * mse(value, target)``, over the entries of ``weight``."""
    return shared_loss("actor_critic")(surrogate, value, target, weight, value_coef)


def masked_log_probs(
    logits: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log probabilities and entropy over the ``valid`` actions of the last dimension."""
    log_p = logits.masked_fill(~valid, -torch.inf).log_softmax(-1)
    safe = log_p.masked_fill(~valid, 0.0)
    return log_p, -(safe.exp() * safe * valid).sum(-1)
