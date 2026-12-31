"""A scan taken again replaces its samples, costs its time and draws new errors. SIMULATED data."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_environment import ScanEnvironment
from spectramr.infrastructure.training.scan_settings_environment import SettingsEnvironment

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

PATIENT = ("train", "brain/healthy", 0)
FREE = {
    "actions": "settings", "baselines": ["random", "fixed"],
    "settings": {"families": {"spin_echo": {"tr_ms": [300, 3000], "te_ms": [10, 90]}}, "slots": 3},
    "menu": {n: {"scan": {"tr_ms": tr, "te_ms": 15}} for n, tr in (("t1w", 500), ("pdw", 3000))},
}  # fmt: skip


def _env(redo: bool = True, free: bool = False, budget: float = 60.0, **over):
    agent = agent_block(
        **{"redo": redo, "limits": {"budget_s": budget}, **(FREE if free else {}), **over}
    )
    kind = SettingsEnvironment if free else ScanEnvironment
    return kind(twin_data(), agent, SeedPlan(master=1), torch.device("cpu"))


@pytest.mark.parametrize("free", [False, True])
def test_the_last_scan_is_replaced_and_paid_twice(free: bool) -> None:
    env = _env(free=free)
    plain = _env(redo=False, free=free)
    assert env.actions == plain.actions + 1
    draws = [[0.3] * env.params] if free else None
    episode = env.reset([PATIENT], [None])
    env.step(episode, [0], draws)
    at = 1 if free else 0
    before, spent = episode.kspace[0].clone(), episode.used[0]
    cost = env.step(episode, [env.actions - 1], draws)[0]
    assert cost == pytest.approx((episode.used[0] - spent) / 60) and cost > 0
    assert episode.redone == [1]
    assert episode.averages[0, at] == (1 if free else 2)
    assert not torch.equal(episode.kspace[0, at], before[at])
    others = [i for i in range(len(before)) if i != at]
    assert torch.equal(episode.kspace[0, others], before[others])
    second = episode.kspace[0, at].clone()
    env.step(episode, [env.actions - 1], draws)
    assert not torch.equal(episode.kspace[0, at], second)  # a third draw, not the first again


def test_it_is_masked_when_its_time_does_not_fit() -> None:
    env = _env(budget=30.0)
    episode = env.reset([PATIENT], [None])
    assert env.valid(episode)[0, -1]
    while env.valid(episode)[0, -1]:
        env.step(episode, [env.actions - 1])
    assert episode.used[0] <= 30.0
    with pytest.raises(ValueError, match="masked"):
        env.step(episode, [env.actions - 1])


def test_choosing_a_scanner_and_redoing_are_different_actions() -> None:
    env = _env(scanners=["nominal", "low"])
    episode = env.reset([PATIENT], [None])
    assert env.valid(episode)[0].tolist() == [False] * 4 + [True, True, False]
    env.step(episode, [5])
    assert episode.presets == ["low"] and env.valid(episode)[0, -1]
