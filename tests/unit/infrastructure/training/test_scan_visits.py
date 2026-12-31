"""A patient who comes back: the disease has developed, the place and the scanner stay. SIMULATED."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_environment import ScanEnvironment
from spectramr.infrastructure.training.scan_visits import begin_next

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

VISITS = {"count": 3, "course": {"now_days": [60, 90], "interval_days": [60, 120]}}
ILL, WELL = ("train", "brain/tumour", 0), ("train", "brain/healthy", 0)


def _env(classes=("brain/healthy", "brain/tumour"), **over) -> ScanEnvironment:
    data = twin_data().model_copy(update={"patients": list(classes)})
    agent = agent_block(**{"visits": VISITS, **over})
    return ScanEnvironment(data, agent, SeedPlan(master=1), torch.device("cpu"))


def test_a_tumour_changes_between_visits_and_a_healthy_brain_does_not() -> None:
    env = _env()
    scenes = [[env._scene((*p, v), "nominal")[0] for v in range(3)] for p in (ILL, WELL)]
    areas = [float((maps.lesion > 0).sum()) for maps in scenes[0]]
    assert len(set(areas)) > 1
    assert torch.equal(scenes[1][0].t1_ms, scenes[1][2].t1_ms)
    days = [env.visits.day((*ILL, v)) for v in range(3)]
    assert days[0] == 0 and 60 <= days[1] <= 120 and 60 <= days[2] - days[1] <= 120


def test_a_new_visit_has_its_own_budget_and_nothing_of_the_scans_before() -> None:
    env = _env()
    episode = env.reset([ILL, WELL], [None, None])
    env.step(episode, [0, 0])
    kept = episode.kspace[1].clone()
    used = list(episode.used)
    begin_next(env, episode, 0)
    assert episode.patients == [(*ILL, 1), (*WELL, 0)]
    assert episode.takes == [[1, 0, 0], [2, 0, 0]]
    assert episode.used == [pytest.approx(used[0] / 2), used[1]]
    assert torch.equal(episode.kspace[1], kept)
    first = env._scan((*ILL, 0), "nominal", 0, 0).measured
    assert not torch.equal(episode.kspace[0, 0], first)


def test_an_agent_without_visits_keeps_its_patients_and_seeds() -> None:
    env = _env(visits=None)
    assert env.visits is None
    assert env.reset([ILL], [None]).patients == [ILL]


def test_what_cannot_develop_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="nothing changes"):
        _env(["brain/healthy"])
    with pytest.raises(ValueError, match="has no disease course"):
        _env(["brain/meningioma"])
