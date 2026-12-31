"""The policy starts uniform and the value at zero."""

from __future__ import annotations

from typing import get_args

import pytest
import torch

from spectramr.config.schemas.training.scan_agent import PolicyNetworkSchema
from spectramr.infrastructure.training.scan_policy_net import (
    POLICY_NETWORKS,
    AgentNets,
    register_policy_network,
)


def test_a_new_policy_is_uniform() -> None:
    nets = AgentNets("rl_acquisition_agent", 3, 5, 16, 8)
    logits, value = nets(torch.randn(2, 3, 16, 16), torch.zeros(2, 1, 16, 16))
    assert logits.shape == (2, 5) and value.shape == (2,)
    assert logits.abs().sum() == 0 and value.abs().sum() == 0


def test_a_name_is_registered_once() -> None:
    with pytest.raises(ValueError, match="twice"):
        register_policy_network("rl_acquisition_agent")(lambda *a: None)


def test_settings_add_a_mean_and_log_std_for_each_family_starting_at_zero() -> None:
    nets = AgentNets("rl_acquisition_agent", 3, 4, 16, 8, settings=(2, 6))
    logits, _value, params = nets(torch.randn(2, 3, 16, 16), torch.zeros(2, 1, 16, 16))
    assert logits.shape == (2, 4) and params.shape == (2, 2, 2, 6) and params.abs().sum() == 0


def test_the_transformer_policy_starts_uniform_and_reads_every_patch() -> None:
    nets = AgentNets("patch_transformer", 3, 5, 32, 16, settings=(2, 6))
    planes, mask = torch.randn(2, 3, 32, 32, requires_grad=True), torch.zeros(2, 1, 32, 32)
    logits, value, params = nets(planes, mask)
    assert logits.shape == (2, 5) and value.shape == (2,) and params.shape == (2, 2, 2, 6)
    assert logits.abs().sum() == 0 and value.abs().sum() == 0
    torch.nn.init.normal_(nets.policy.head.weight)
    nets(planes, mask)[0].square().sum().backward()
    assert (planes.grad.unfold(2, 8, 8).unfold(3, 8, 8).abs().sum((1, 4, 5)) > 0).all()


@pytest.mark.parametrize("name", ["rl_acquisition_agent", "patch_transformer"])
def test_autocast_does_not_change_the_policy(name: str) -> None:
    nets = AgentNets(name, 3, 5, 32, 16, settings=(2, 6), history=True)
    for weight in nets.parameters():
        torch.nn.init.normal_(weight, std=0.1)
    state = torch.randn(4, 3, 32, 32), torch.rand(4, 1, 32, 32), torch.rand(4, 6, 25)
    plain = nets(*state)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = nets(*state)
    assert all(b.dtype == torch.float32 for b in mixed)
    assert all(torch.equal(a, b) for a, b in zip(plain, mixed, strict=True))


def test_the_schema_offers_the_registered_networks() -> None:
    names = PolicyNetworkSchema.model_fields["name"].annotation
    assert set(get_args(names)) == set(POLICY_NETWORKS)
