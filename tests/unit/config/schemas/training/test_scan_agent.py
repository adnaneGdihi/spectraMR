"""``training.multi_parameter.scan_agent``: what it refuses."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.scan_agent import ScanAgentSchema
from spectramr.infrastructure.training.policy_gradient import POLICY_ALGORITHMS
from spectramr.infrastructure.training.scan_policy_net import POLICY_NETWORKS
from spectramr.infrastructure.training.strategies.scan_agent_baselines import SCAN_BASELINES
from spectramr.infrastructure.training.strategies.scan_agent_objective import REWARD_SCALES


def _block(**over: object) -> dict:
    row = {"scan": {"tr_ms": 500, "te_ms": 15}}
    return {
        "algorithm": {"name": "ppo"},
        "menu": {"a": row, "b": row},
        "localiser": "a",
        "mapper": {"checkpoint": "run"},
        "limits": {"budget_s": 100},
        **over,
    }


@pytest.mark.parametrize(
    "over",
    [
        {"algorithm": {"name": "dqn"}},
        {"algorithm": {"name": "reinforce", "clip": 0.2}},
        {"reward": {"error_weight": 0.0}},
        {"localiser": "c"},
        {"baselines": ["oracle"]},
        {"network": {"name": "mlp"}},
        {"unread": 1},
    ],
)
def test_refuses(over: dict) -> None:
    with pytest.raises(ValidationError):
        ScanAgentSchema(**_block(**over))


def test_uncertainty_only_reward_must_be_meant() -> None:
    reward = {"error_weight": 0.0, "allow_uncertainty_only": True}
    assert ScanAgentSchema(**_block(reward=reward)).reward.error_weight == 0.0


def test_every_advertised_name_is_registered() -> None:
    schema = ScanAgentSchema.model_json_schema()
    defs = schema["$defs"]
    algorithms = {
        defs[n]["properties"]["name"]["const"]
        for n in ("ContextualBanditSchema", "ReinforceSchema", "PPOSchema")
    }
    assert algorithms == set(POLICY_ALGORITHMS)
    assert set(schema["properties"]["baselines"]["items"]["enum"]) == set(SCAN_BASELINES)
    assert set(defs["ScanRewardSchema"]["properties"]["scale"]["enum"]) == set(REWARD_SCALES)
    network = defs["PolicyNetworkSchema"]["properties"]["name"]
    assert set(network["enum"]) == set(POLICY_NETWORKS)


@pytest.mark.parametrize(
    "over, message",
    [
        ({"actions": "settings"}, "goes with"),
        ({"settings": {"families": {"spin_echo": {"tr_ms": [9, 99], "te_ms": [2, 8]}}}}, "goes"),
    ],
)
def test_settings_go_with_their_action_mode(over: dict, message: str) -> None:
    from tests.unit.infrastructure.training._scan_harness import agent_block

    with pytest.raises(ValueError, match=message):
        agent_block(**over)


@pytest.mark.parametrize(
    "over, message",
    [
        ({"state": "history"}, "state"),
        ({"state_outputs": ["ghost"]}, "state_outputs"),
        ({"state_outputs": ["b1", "b1"]}, "repeats"),
        ({"mapper_updates": 2}, "joint"),
        ({"mapper_replay": 2}, "joint"),
        ({"baselines": ["fisher_design"]}, "actions: settings"),
        ({"baselines": ["best_plan"]}, "actions: settings"),
        ({"plan_candidates": 0}, "plan_candidates"),
    ],
)
def test_state_replay_and_plan_knobs_are_refused_where_unread(over: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ScanAgentSchema(**_block(**over))


def test_the_defaults_are_the_counts_state_and_one_mapper_update() -> None:
    agent = ScanAgentSchema(**_block(joint=True))
    assert (agent.state, agent.mapper_updates, agent.mapper_replay) == ("counts", 1, 1)
