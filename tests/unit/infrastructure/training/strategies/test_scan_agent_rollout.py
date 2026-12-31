"""A step is rewarded by the fall of the score, per step or per minute of scan."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.scan_agent_rollout import REWARD_SCALES


def test_the_reward_scales() -> None:
    fall, minutes = torch.tensor([1.0, 1.0]), torch.tensor([2.0, 0.0])
    assert REWARD_SCALES["total"](fall, minutes).tolist() == [1.0, 1.0]
    assert REWARD_SCALES["per_minute"](fall, minutes).tolist() == [0.5, 1.0]
