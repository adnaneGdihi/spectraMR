"""A plan plays on the environment for the scan time its arithmetic says, and the design's bound
is no worse than a random plan's."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.scan_design import (
    DESIGN_SIGNALS,
    fisher_design,
    random_plan,
)

from .test_scan_settings_environment import FAMILIES, PATIENTS, _env

pytest.importorskip("spectramr_io.pulseq")


def _replay(env, plan) -> float:
    episode = env.reset(PATIENTS[:1], ["nominal"])
    for f, fractions in plan:
        assert bool(env.valid(episode)[0, f])
        env.step(episode, [f], [list(fractions)])
    assert not env.valid(episode)[0, : env.stop].any() or sum(episode.takes[0]) >= env.max_scans
    return episode.used[0]


def test_every_family_has_a_design_signal() -> None:
    assert set(FAMILIES) <= set(DESIGN_SIGNALS)


def test_a_random_plan_fills_the_budget_and_plays_as_written() -> None:
    env = _env(scanners=("nominal",))
    plan = random_plan(env, "nominal", torch.Generator().manual_seed(0))
    assert plan and _replay(env, plan) <= 60 + 1e-6


def test_the_design_has_a_lower_bound_than_one_random_plan() -> None:
    env = _env(scanners=("nominal",))

    def design(trials: int):
        gen = torch.Generator().manual_seed(0)
        return fisher_design(env, "nominal", PATIENTS, 9.0, gen, voxels=64, trials=trials)

    (_, one), (plan, many) = design(1), design(60)
    assert many <= one and many > 0
    assert _replay(env, plan) <= 60 + 1e-6


def test_a_family_at_half_the_matrix_has_the_same_noise_on_the_targets_grid() -> None:
    from spectramr.infrastructure.training.scan_design import _noise

    full = _env(scanners=("nominal",))
    coarse = {**FAMILIES, "spin_echo": {**FAMILIES["spin_echo"], "matrix": 16}}
    half = _env(scanners=("nominal",), families=coarse)
    a, b = (_noise(env, "nominal", PATIENTS[0])["spin_echo", ()] for env in (full, half))
    assert a == pytest.approx(b, rel=0.02)
