"""The scan objective on a toy menu in which one scan is clearly best: every algorithm finds it,
and the validation reports the win over each baseline."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.training.scan_agent import ScanAgentSchema
from spectramr.infrastructure.training.scan_policy_net import AgentNets
from spectramr.infrastructure.training.strategies.scan_agent_objective import ScanAgentObjective
from spectramr.infrastructure.training.strategies.scan_agent_scoring import score_batch
from tests.unit.infrastructure.training._scan_harness import bare_objective, train

SIDE = 8
NAMES = ["localiser", "weak", "best"]
#: What one scan of each row takes off the log error of the maps.
GAIN = torch.tensor([0.0, 0.05, 0.5])


class ToyEnv:
    """Three scans of one second each, two of which fit after the localiser."""

    actions, stop, scanner_end, longest_episode, params, choices = 4, 3, 4, 3, 0, NAMES
    recorded = redo = False

    def __init__(self) -> None:
        self.menu = SimpleNamespace(
            names=NAMES, presets=["p"], choose=False, localiser=0,
            rows={n: SimpleNamespace(nex=1) for n in NAMES},
            limits=SimpleNamespace(budget_s=3.0), config=SimpleNamespace(patients=["brain/healthy"]),
        )  # fmt: skip

    def reset(self, patients, presets):
        n = len(patients)
        return SimpleNamespace(
            takes=[[1, 0, 0] for _ in range(n)], used=[1.0] * n, done=[False] * n,
            chosen=[True] * n, presets=["p"] * n,
        )  # fmt: skip

    def valid(self, episode):
        rows = [[not d, not d, not d, True] for d in episode.done]
        return torch.tensor(rows)

    def counts(self, episode):
        return [[t / 4.0 for t in row] for row in episode.takes]

    def cycle_rows(self, episode, valid):
        rows = valid[:, : self.stop]
        return rows, torch.tensor(episode.takes), 0

    def step(self, episode, actions, draws=None):
        for b, a in enumerate(actions):
            if a == self.stop:
                episode.done[b] = True
            elif not episode.done[b]:
                episode.takes[b][a] += 1
                episode.used[b] += 1.0
                episode.done[b] = episode.used[b] >= 3.0
        return [0.0 if a == self.stop else 1 / 60 for a in actions]

    def observe(self, episode):
        takes = torch.tensor(episode.takes, dtype=torch.float32)
        images = takes[:, :, None, None].expand(-1, -1, SIDE, SIDE)
        return {
            "observed_contrasts": images, "present": (takes > 0).float(),
            "scale": torch.ones(len(episode.takes)),
        }  # fmt: skip

    def truth(self, episode, scale):
        n = len(episode.takes)
        one = torch.ones(n, 1, SIDE, SIDE)
        return {"t1_ms": 1000 * one, "map_mask": one, "lesion_mask": 0 * one}


class ToyMapper(torch.nn.Module):
    def forward(self, observed, present=None):
        error = 1.0 - (observed[:, :, 0, 0] * GAIN).sum(1)
        t1 = 1000 * error.exp()[:, None, None, None].expand(-1, 1, SIDE, SIDE)
        one = torch.ones_like(t1)
        return {"t1_ms": t1, "t2_ms": 100 * one, "pd": one, "adc": 1e-3 * one}


def _objective(algorithm: str, tmp_path) -> ScanAgentObjective:
    agent = ScanAgentSchema(
        algorithm={"name": algorithm, "optimizer": {"learning_rate": 0.01}},
        menu={n: {"scan": {"tr_ms": 1000, "te_ms": 10}} for n in NAMES},
        localiser="localiser",
        mapper={"checkpoint": "unused"},
        limits={"budget_s": 3},
        network={"image_size": SIDE, "hidden_dim": 16},
        reward={"uncertainty_weight": 0.0},
        baselines=["random", "fixed", "best_single"],
        selection_patients=2,
    )
    nets = AgentNets("rl_acquisition_agent", 11, 4, SIDE, 16)
    patients = [("probe", "brain/healthy", i) for i in range(4)]
    return bare_objective(agent, ToyEnv(), ToyMapper(), nets, tmp_path, patients)


@pytest.mark.parametrize("algorithm", ["contextual_bandit", "reinforce", "ppo"])
def test_every_algorithm_finds_the_best_scan(algorithm: str, tmp_path) -> None:
    torch.manual_seed(0)
    objective = _objective(algorithm, tmp_path)
    batch = {}
    train(objective, 80)
    scores = score_batch(objective, batch)
    assert float(scores["val_agent_policy_share_best"]) == pytest.approx(2 / 3)
    assert float(scores["val_agent_win_random"]) > 0
    assert float(scores["val_agent_win_fixed"]) > 0
    assert float(scores["val_agent_win_best_single"]) == pytest.approx(0.0, abs=1e-6)
    assert float(scores["val_loss"]) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("algorithm", ["contextual_bandit", "reinforce", "ppo"])
def test_steps_played_for_another_ranks_longer_episodes_change_nothing(
    algorithm: str, tmp_path
) -> None:
    def gradients(collective: bool) -> list[torch.Tensor]:
        torch.manual_seed(0)
        objective = _objective(algorithm, tmp_path)
        if collective:  # another rank always wants the longest episode
            objective.goes_on = lambda episode: True
        objective.step_configs({})[0]["closure"]().backward()
        found = [p.grad for p in objective.strategy._agent_nets.parameters()]
        return [g for g in found if g is not None]

    short, long = gradients(False), gradients(True)
    assert max(float(g.abs().max()) for g in short) > 0.1
    for a, b in zip(short, long, strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)
