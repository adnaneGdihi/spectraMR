"""The two losses move the network toward the chain that closes the gap."""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch

from spectramr.config.schemas.training.degradation_policy import DegradationPolicyConfig
from spectramr.infrastructure.physics.quality_env import QualityEnv
from spectramr.infrastructure.training.strategies.degradation_policy_objective import (
    PolicyObjective,
    policy_gradient_loss,
    regression_loss,
)
from spectramr.models.generators.degradation_policy import DegradationPolicyNet


def _setup() -> tuple[DegradationPolicyNet, QualityEnv, list, torch.Tensor]:
    torch.manual_seed(0)
    env = QualityEnv(
        ["complex_gaussian", "resolution_snr"],
        ["tenengrad_variance", "laplacian_variance"],
        percentile=99.0,
        seed=3,
    )
    y, x = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    disc = ((x**2 + y**2) < 0.5).float() + 0.02 * torch.rand(48, 48)
    volume = env.prepare(disc.expand(1, -1, -1))
    net = DegradationPolicyNet(axes=env.axes, attributes=env.attributes, hidden=16)
    return net, env, [volume], torch.stack([env.describe(volume)])


def test_policy_gradient_raises_the_reward_of_the_axis_that_reaches_the_target() -> None:
    net, env, volumes, source = _setup()
    target = torch.stack([env.describe(env.apply(volumes[0], [0, 1], [0.5, 0.8]))])
    state = env.state(source, target)
    before = cast(torch.Tensor, net.heads(net(state)).on.probs)[0, 1].item()
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(40):
        opt.zero_grad()
        policy_gradient_loss(
            net, env, volumes, source, target, samples=8, step_cost=0.0, entropy=0.01
        )["loss_total"].backward()
        opt.step()
    assert cast(torch.Tensor, net.heads(net(state)).on.probs)[0, 1].item() > max(before, 0.7)


def test_regression_learns_the_true_chain() -> None:
    net, env, _, source = _setup()
    on, theta = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.8, 0.0]])
    target = source * 1.5
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(150):
        opt.zero_grad()
        regression_loss(net, env, source, target, on, theta)["loss_total"].backward()
        opt.step()
    heads = net.heads(net(env.state(source, target)))
    assert (cast(torch.Tensor, heads.on.probs) > 0.5).tolist() == [[True, False]]
    assert abs(heads.strength.mean[0, 0].item() - 0.8) < 0.1


def _objective(**extra) -> tuple[PolicyObjective, DegradationPolicyNet]:
    torch.manual_seed(0)
    axes = ["gradient_delay", "rigid_motion"]
    attributes = ["tenengrad_variance", "laplacian_variance"]
    cfg = DegradationPolicyConfig(axes=axes, attributes=attributes, target="simulated", **extra)
    net = DegradationPolicyNet(axes=axes, attributes=attributes, hidden=8)
    return PolicyObjective(cfg, net), net


def _batch() -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    return (((x**2 + y**2) < 0.5).float() + 0.02 * torch.rand(48, 48)).expand(2, 1, -1, -1)


def test_the_chosen_delay_and_motion_are_reported_in_physical_units() -> None:
    ranges = {"gradient_delay": {"start": 0.0, "end": 0.8}, "rigid_motion": {"start": 0, "end": 4}}
    objective, net = _objective(severity_axes=ranges)
    with torch.no_grad():  # the delay always on, the motion never
        net.actions.bias[:2] = torch.tensor([20.0, -20.0])
    batch = objective.target_batch = _batch()
    out = objective.predict(batch)
    scores = objective.scores
    assert not torch.equal(out, torch.stack([objective._quality.prepare(v) for v in batch]))
    assert (scores["quality_gradient_delay_on"], scores["quality_rigid_motion_on"]) == (1.0, 0.0)
    assert 0.0 < scores["quality_gradient_delay_value"] < 0.8
    assert math.isnan(scores["quality_rigid_motion_value"])
    assert net.get_extra_state()["severity_axes"].keys() == ranges.keys()


def test_without_ranges_nothing_is_added_to_the_scores_or_the_weights() -> None:
    objective, net = _objective()
    batch = objective.target_batch = _batch()
    objective.predict(batch)
    assert set(objective.scores) == {"quality_gap_closed", "quality_axes_on"}
    assert "severity_axes" not in net.get_extra_state()


def test_a_range_of_the_model_that_the_training_block_does_not_have_is_refused() -> None:
    cfg = DegradationPolicyConfig(axes=["rigid_motion"], attributes=["tenengrad_variance"])
    net = DegradationPolicyNet(
        axes=cfg.axes, attributes=cfg.attributes, severity_axes={"rigid_motion": {"end": 3.0}}
    )
    with pytest.raises(ValueError, match="severity_axes"):
        PolicyObjective(cfg, net)
