"""The further columns of an agent's history, and the scans of earlier visits. SIMULATED data."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.scan_history import (
    HISTORY_EXTRAS,
    ScanSetEncoder,
    history_of,
)
from spectramr.infrastructure.training.scan_history_extra import (
    VisitHistory,
    extra_width,
    history_with_extras,
)

from .test_scan_choices import FAMILIES, _env

pytest.importorskip("spectramr_io.pulseq")


def test_freed_settings_and_told_faults_are_columns_before_the_last() -> None:
    env = _env({"spin_echo": FAMILIES["spin_echo"]}, state="settings", faults={"read": ["noise"]})
    env.note_faults()
    agent = SimpleNamespace(faults=SimpleNamespace(read=["noise"]), visits=None)
    episode = env.reset([("train", "brain/healthy", 0)], ["nominal"])
    env.step(episode, [0], [[0.0] * env.params])
    observation = env.observe(episode)
    assert extra_width(env, agent) == 4  # matrix, slice, the strength, whether it is known
    full = history_with_extras(env, agent, episode, observation)
    plain = history_of(env, episode, observation)
    assert torch.equal(full[..., : 12 + HISTORY_EXTRAS], plain[..., :-1])
    assert torch.equal(full[..., -1], plain[..., -1])
    assert full[0, 1, -5:-3].tolist() == pytest.approx(torch.tensor([16.0, 3.0]).log1p().tolist())
    assert full[0, 1, -3] > 0 and full[0, 1, -2] == 1 and not full[0, 2:].any()
    assert ScanSetEncoder(further=4)(full).shape == (1, ScanSetEncoder().out_channels)


def test_an_arm_without_options_has_the_history_it_had() -> None:
    env = _env({"spin_echo": {"tr_ms": [50, 3000], "te_ms": [8, 60]}})
    agent = SimpleNamespace(faults=None, visits=None)
    episode = env.reset([("train", "brain/healthy", 0)], ["nominal"])
    observation = env.observe(episode)
    assert extra_width(env, agent) == 0
    assert torch.equal(
        history_with_extras(env, agent, episode, observation), history_of(env, episode, observation)
    )


def test_earlier_scans_keep_their_place_and_state_their_age() -> None:
    kept = VisitHistory(3)
    now = torch.zeros(2, 2, 4)
    now[:, 0] = torch.tensor([5.0, 6.0, 0.0, 1.0])
    assert not kept.joined(now, torch.zeros(2))[:, 2:].any()
    kept.keep(torch.tensor([True, False]), [0, 0], torch.tensor([10.0, 0.0]), now)
    out = kept.joined(now, torch.tensor([375.0, 0.0]))
    assert out.shape == (2, 6, 4)
    assert out[0, 2].tolist() == [5.0, 6.0, 1.0, 1.0]  # one year ago
    assert not out[1, 2:].any() and not out[0, 3:].any()
    kept.keep(torch.tensor([True, False]), [1, 0], torch.tensor([375.0, 0.0]), now * 2)
    assert kept.joined(now, torch.tensor([375.0, 0.0]))[0, 4, 0] == 10.0
