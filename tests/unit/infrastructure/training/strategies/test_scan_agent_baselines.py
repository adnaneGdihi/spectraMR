"""The baselines respect the mask: the menu in turn, one row repeated, stop when nothing fits."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_environment import ScanEnvironment
from spectramr.infrastructure.training.strategies import scan_agent_baselines
from spectramr.infrastructure.training.strategies.scan_agent_baselines import SCAN_BASELINES, Turn

from .._scan_harness import agent_block, twin_data


def _turn(valid: list[list[int]], takes: list[list[int]], single: int = -1, redo: int = 0) -> Turn:
    actions = len(valid[0])
    env: Any = SimpleNamespace(stop=3, actions=actions, scanner_end=actions - redo)
    env.cycle_rows = partial(ScanEnvironment.cycle_rows, env)
    return Turn(
        env=env, episode=SimpleNamespace(takes=takes), observation={},
        maps={}, valid=torch.tensor(valid, dtype=torch.bool),
        generator=torch.Generator().manual_seed(0), likelihood="none", single=single,
    )  # fmt: skip


def test_fixed_goes_through_the_menu_again() -> None:
    turn = _turn([[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 0, 1]], [[1, 0, 0], [1, 0, 1], [1, 1, 1]])
    assert SCAN_BASELINES["fixed"](turn).tolist() == [1, 0, 3]


def test_best_single_repeats_one_row_until_it_no_longer_fits() -> None:
    turn = _turn([[1, 1, 1, 1], [1, 1, 0, 1]], [[1, 0, 0]] * 2, single=2)
    assert SCAN_BASELINES["best_single"](turn).tolist() == [2, 3]


def test_random_stops_only_when_nothing_fits() -> None:
    turn = _turn([[0, 1, 0, 1], [0, 0, 0, 1]], [[1, 0, 0]] * 2)
    for _ in range(8):
        assert SCAN_BASELINES["random"](turn).tolist() == [1, 3]


def test_no_baseline_repeats_a_scan_through_the_redo_action() -> None:
    turn = _turn([[0, 1, 0, 1, 1], [0, 0, 0, 1, 1]], [[1, 0, 0]] * 2, redo=1)
    assert SCAN_BASELINES["fixed"](turn).tolist() == [1, 3]
    for _ in range(8):
        assert SCAN_BASELINES["random"](turn).tolist() == [1, 3]


def test_a_scanner_is_chosen_before_any_scan() -> None:
    turn = _turn([[0, 0, 0, 0, 1, 1]], [[0, 0, 0]])
    assert SCAN_BASELINES["fixed"](turn).tolist() == [4]
    assert SCAN_BASELINES["random"](turn).item() in (4, 5)


def test_greedy_gives_every_matrix_the_noise_its_scan_has_on_the_targets_grid(monkeypatch) -> None:
    pytest.importorskip("spectramr_io.pulseq")
    env = ScanEnvironment(
        twin_data(),
        agent_block(
            menu={
                "t1w": {"scan": {"tr_ms": 500, "te_ms": 15}},
                "coarse": {"scan": {"tr_ms": 500, "te_ms": 15, "matrix": 16}, "nex": 4},
            }
        ),
        SeedPlan(master=1),
        torch.device("cpu"),
    )
    episode = env.reset([("train", "brain/tumour", 1)], ["nominal"])
    observation = env.observe(episode)
    seen = []

    def information(_e, _v, _p, noise, width, fraction, _m):
        seen.append(noise / width)
        return fraction

    monkeypatch.setattr(scan_agent_baselines, "scan_information", information)
    monkeypatch.setattr(scan_agent_baselines, "std_of", lambda maps, name, _: maps[name])
    maps = {name: torch.ones(1, 1, 32, 32) for name in ("t1", "t2", "pd", "adc")}
    gen = torch.Generator()
    scan_agent_baselines.SCAN_BASELINES["greedy"](
        Turn(env, episode, observation, maps, env.valid(episode), gen, "laplace")
    )
    full, coarse = seen[0][0].tolist()
    assert coarse == pytest.approx(full / 2)  # four averages, whatever the matrix
    scan = env._scan(episode.patients[0], "nominal", 1, 0)
    assert float(scan.noise_std) * 32 / 16 == pytest.approx(
        2 * coarse * float(observation["scale"].reshape(-1)[0]), rel=0.02
    )
