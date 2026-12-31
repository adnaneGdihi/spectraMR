"""The scene of a visit: the patient in the same place, the scanner's errors drawn again. SIMULATED."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.scan_scene import make_scene, truth_of

from .test_scan_visits import ILL, WELL, _env

pytest.importorskip("spectramr_io.pulseq")


def test_the_first_visit_is_the_scene_an_agent_without_visits_has() -> None:
    env, plain = _env(), _env(visits=None)
    ours = make_scene(env.menu, env.visits, (*WELL, 0), "nominal")[0]
    theirs = make_scene(plain.menu, None, WELL, "nominal")[0]
    assert torch.equal(ours.t1_ms, theirs.t1_ms) and torch.equal(ours.pd, theirs.pd)


def test_the_truth_is_that_of_the_current_visit() -> None:
    env = _env()
    episode = env.reset([ILL], [None])
    before = truth_of(env, episode, torch.ones(1))["t2_ms"]
    episode.patients[0] = (*ILL, 2)
    assert not torch.equal(truth_of(env, episode, torch.ones(1))["t2_ms"], before)
