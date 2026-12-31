"""What several visits, faults and a reward without truth cannot be combined with."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.training.scan_agent_options import (
    ScanFaultsSchema,
    ScanRewardSchema,
    ScanVisitsSchema,
)
from tests.unit.infrastructure.training._scan_harness import agent_block


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"read": ["movement"]}, "are not of"),
        ({}, "names no fault"),
        ({"read": ["noise"], "estimate": ["noise"], "reward_weight": 1}, "twice"),
        ({"estimate": ["noise"]}, "go together"),
        ({"read": ["noise"], "reward_weight": 1}, "go together"),
    ],
)
def test_faults_are_named_once_and_used(over: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ScanFaultsSchema(**over)


def test_a_reward_reads_something_and_says_so_when_it_reads_no_truth() -> None:
    assert ScanRewardSchema(error_weight=0, kspace_weight=1).kspace_weight == 1
    with pytest.raises(ValueError, match="allow_uncertainty_only"):
        ScanRewardSchema(error_weight=0)
    with pytest.raises(ValueError, match="read the true maps"):
        ScanRewardSchema(error_weight=0, kspace_weight=1, truth_free=True)
    with pytest.raises(ValueError, match="weighs nothing"):
        ScanRewardSchema(error_weight=0, uncertainty_weight=0, allow_uncertainty_only=True)


def test_one_visit_is_no_course() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 2"):
        ScanVisitsSchema(count=1)


def test_told_faults_need_the_scans_had() -> None:
    with pytest.raises(ValueError, match="state: settings"):
        agent_block(faults={"read": ["noise"]})
    blind = {"error_weight": 0, "lesion_boost": 0, "kspace_weight": 1, "truth_free": True}
    with pytest.raises(ValueError, match="reads the simulation's faults"):
        agent_block(reward=blind, faults={"estimate": ["noise"], "reward_weight": 1})


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"reward": {"scale": "per_minute"}}, "per_minute"),
        ({"algorithm": {"name": "contextual_bandit"}}, "no return over steps"),
    ],
)
def test_what_a_visit_leaves_unknown_is_charged_as_it_is_earned(over: dict, match: str) -> None:
    agent_block(**over)
    agent_block(visits={"count": 2})
    with pytest.raises(ValueError, match=match):
        agent_block(visits={"count": 2}, **over)
