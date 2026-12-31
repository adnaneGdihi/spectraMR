"""The log probability is that of the draw, over the settings the chosen family has."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.policy_actions import (
    draw_settings,
    sample_discrete,
    settings_log_prob,
)


def test_the_log_probability_is_the_gaussian_of_the_played_settings() -> None:
    params = torch.randn(3, 2, 2, 4, generator=torch.Generator().manual_seed(0))
    actions = torch.tensor([0, 1, 2])  # the third stops
    u = draw_settings(params, actions, 0.5, torch.Generator().manual_seed(1), sample=True)
    used = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    probs = torch.tensor([[0.5, 0.25, 0.25]] * 3)
    log_p, entropy = settings_log_prob(params, actions, u, used, probs, 0.5)
    for b, family in enumerate((0, 1)):
        mean, log_std = params[b, family]
        normal = torch.distributions.Normal(mean, (log_std + torch.tensor(0.5).log()).exp())
        torch.testing.assert_close(log_p[b], (normal.log_prob(u[b]) * used[family]).sum())
    assert log_p[2] == 0 and entropy.shape == (3,)
    assert torch.equal(draw_settings(params, actions, 0.5, torch.Generator(), sample=False)[0],
                       params[0, 0, 0])  # fmt: skip


def test_the_discrete_draw_follows_its_probabilities() -> None:
    log_p = torch.tensor([[0.7, 0.3, 0.0]] * 4000).log()
    drawn = sample_discrete(log_p, torch.Generator().manual_seed(0))
    assert abs(float((drawn == 0).float().mean()) - 0.7) < 0.03 and int(drawn.max()) == 1
