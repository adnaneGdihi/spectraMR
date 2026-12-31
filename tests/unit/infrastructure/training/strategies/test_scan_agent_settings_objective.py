"""Free settings on a problem with a known answer: two tissues whose signal difference is largest
at TE* = ln(T2b/T2a)/(1/T2a - 1/T2b) and TR* = ln(T1b/T1a)/(1/T1a - 1/T1b). Every algorithm finds
both, through the environment's own reparametrisation; a resumed run repeats the next draws."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.config.schemas.training.scan_agent import ScanAgentSchema
from spectramr.infrastructure.training.scan_policy_net import AgentNets
from spectramr.infrastructure.training.scan_settings import PARAMS, FamilyBox, Floors, setting
from spectramr.infrastructure.training.strategies.scan_agent_baselines import SCAN_BASELINES
from tests.unit.infrastructure.training._scan_harness import bare_objective, train

SIDE = 8
T1, T2 = (800.0, 1600.0), (80.0, 160.0)


def _best(pair: tuple[float, float]) -> float:
    a, b = pair
    return math.log(b / a) / (1 / a - 1 / b)


RANGES = SimpleNamespace(
    tr_ms=(100.0, 4000.0), te_ms=(10.0, 300.0), ti_ms=None, flip_deg=None, b_value=None,
    averages=(1, 1),
)  # fmt: skip
BOX = FamilyBox("spin_echo", RANGES, Floors([0.0], [5.0], 1.0), lines=1)


class ToyEnv:
    """One spin echo and nothing else; its contrast is what the toy mapper's error falls by."""

    actions, stop, longest_episode, params, choices, total = 2, 1, 1, len(PARAMS), ["se"], 2
    scanner_end = 2
    recorded = redo = False
    used_params = torch.tensor([[float(p in ("tr_ms", "te_ms")) for p in PARAMS]])

    def __init__(self) -> None:
        self.menu = SimpleNamespace(
            presets=["p"], choose=False, limits=SimpleNamespace(budget_s=10.0)
        )
        self.played: list[dict] = []

    def reset(self, patients, presets):
        n = len(patients)
        return SimpleNamespace(
            takes=[[0] for _ in range(n)], used=[0.0] * n, done=[False] * n, chosen=[True] * n,
            presets=["p"] * n, value=[0.0] * n,
        )  # fmt: skip

    def valid(self, episode):
        return torch.tensor([[not d, d] for d in episode.done])

    def counts(self, episode):
        return [[float(t) for t in row] for row in episode.takes]

    def step(self, episode, actions, draws: Any = None):
        for b, action in enumerate(actions):
            if action == 0:
                v = setting(BOX, draws[b], 10.0, 0.0, None, 3.0)
                assert v is not None
                self.played.append(v)
                te, tr = v["te_ms"], v["tr_ms"]
                episode.value[b] = abs(math.exp(-te / T2[0]) - math.exp(-te / T2[1])) + abs(
                    math.exp(-tr / T1[0]) - math.exp(-tr / T1[1])
                )
                episode.takes[b][0] += 1
            episode.done[b] = True
        return [1 / 60] * len(actions)

    def observe(self, episode):
        images = torch.tensor(episode.value)[:, None, None, None].expand(-1, 1, SIDE, SIDE)
        return {
            "observed_contrasts": images,
            "present": torch.tensor(episode.takes, dtype=torch.float32),
            "scale": torch.ones(len(episode.takes)),
        }

    def truth(self, episode, scale):
        one = torch.ones(len(episode.takes), 1, SIDE, SIDE)
        return {"t1_ms": 1000 * one, "map_mask": one, "lesion_mask": 0 * one}


class ToyMapper(torch.nn.Module):
    def forward(self, observed, present=None):
        error = (1.0 - observed[:, :1]).expand(-1, -1, SIDE, SIDE)
        one = torch.ones_like(error)
        return {"t1_ms": 1000 * error.exp(), "t2_ms": 100 * one, "pd": one, "adc": 1e-3 * one}


def _objective(algorithm: str, tmp_path, seed: int = 0) -> Any:
    torch.manual_seed(seed)
    family = {"tr_ms": RANGES.tr_ms, "te_ms": RANGES.te_ms}
    agent = ScanAgentSchema(
        algorithm={"name": algorithm, "optimizer": {"learning_rate": 0.01}},
        menu={n: {"scan": {"tr_ms": 1000, "te_ms": 10}} for n in ("localiser", "other")},
        localiser="localiser",
        actions="settings",
        settings={"families": {"spin_echo": family}},
        mapper={"checkpoint": "unused"},
        limits={"budget_s": 10},
        reward={"uncertainty_weight": 0.0},
        baselines=["random"],
        network={"image_size": SIDE, "hidden_dim": 16},
    )
    nets = AgentNets("rl_acquisition_agent", 9, 2, SIDE, 16, (1, len(PARAMS)))
    patients = [("probe", "brain/healthy", i) for i in range(16)]
    return bare_objective(agent, ToyEnv(), ToyMapper(), nets, tmp_path, patients, seed)


@pytest.mark.parametrize("algorithm", ["contextual_bandit", "reinforce", "ppo"])
def test_every_algorithm_finds_the_best_echo_and_repetition_time(algorithm, tmp_path) -> None:
    objective = _objective(algorithm, tmp_path)
    train(objective, 200)
    objective.env.played.clear()
    patients, presets = objective.patients_of({})
    objective.rollout(patients, presets, torch.Generator().manual_seed(0))
    found = objective.env.played[0]
    assert found["te_ms"] == pytest.approx(_best(T2), rel=0.2)
    assert found["tr_ms"] == pytest.approx(_best(T1), rel=0.25)


def test_a_resumed_run_draws_the_same_next_settings(tmp_path) -> None:
    first = _objective("ppo", tmp_path)
    train(first, 3)
    nets, optimizer = first.strategy._agent_nets, first.strategy._agent_optimizer
    saved = (
        {k: v.clone() for k, v in nets.state_dict().items()},
        __import__("copy").deepcopy(optimizer.state_dict()),
    )
    resumed = _objective("ppo", tmp_path)
    resumed.strategy._agent_nets.load_state_dict(saved[0])
    resumed.strategy._agent_optimizer.load_state_dict(saved[1])
    for objective in (first, resumed):
        objective.env.played.clear()
        train(objective, 2)
    assert first.env.played == resumed.env.played
    fresh = _objective("ppo", tmp_path)
    train(fresh, 2)
    assert fresh.env.played != first.env.played[: len(fresh.env.played)]


def test_a_baseline_that_reads_no_maps_runs_the_mapper_once(tmp_path) -> None:
    objective = _objective("ppo", tmp_path)
    calls: list[int] = []
    objective.mapper.register_forward_hook(lambda *_: calls.append(1))
    patients, presets = objective.patients_of({})
    generator = torch.Generator().manual_seed(0)
    roll = objective.rollout(patients, presets, generator, SCAN_BASELINES["random"])
    assert len(calls) == 1 and roll.error.shape == (16,)
