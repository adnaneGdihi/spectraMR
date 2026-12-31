"""The scans had are read as a set: their order and the padding do not change what is encoded."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.scan_history import _FAMILIES, ScanSetEncoder, history_of
from spectramr.infrastructure.training.scan_policy_net import AgentNets

from .test_scan_settings_environment import PATIENTS, _env

pytest.importorskip("spectramr_io.pulseq")


def test_the_order_of_the_scans_does_not_change_the_code() -> None:
    env = _env(scanners=("nominal",))
    settings = [[0.2] * env.params, [0.4] * env.params]
    codes, histories = [], []
    torch.manual_seed(0)
    encoder = ScanSetEncoder()
    for order in ((0, 1), (1, 0)):
        episode = env.reset(PATIENTS[:1], ["nominal"])
        for k in order:
            env.step(episode, [k], [settings[k]])
        histories.append(history_of(env, episode, env.observe(episode)))
        codes.append(encoder(histories[-1]))
    assert histories[0].shape[1] == env.history_slots == 6
    assert histories[0][0, :, -1].tolist() == [1, 1, 1, 0, 0, 0]
    assert not torch.equal(*histories)  # the slots swap
    torch.testing.assert_close(*codes, rtol=1e-4, atol=1e-5)
    assert torch.equal(histories[0][0, 3:], torch.zeros_like(histories[0][0, 3:]))


def test_the_networks_read_the_history_only_when_asked() -> None:
    plain = AgentNets("rl_acquisition_agent", 4, 3, 16, 8)
    reading = AgentNets("rl_acquisition_agent", 4, 3, 16, 8, history=True)
    assert not any(k.startswith("history") for k in plain.state_dict())
    planes, used = torch.zeros(2, 4, 16, 16), torch.zeros(2, 1, 16, 16)
    assert plain(planes, used, torch.zeros(2, 0))[0].shape == (2, 3)
    assert reading(planes, used, torch.zeros(2, 6, 25))[1].shape == (2,)
    with pytest.raises(ValueError, match="history"):
        reading(planes, used)


def test_the_code_of_a_scan_lists_the_families_an_agent_can_play() -> None:
    """Its width is a weight shape: a family added here refuses every saved agent."""
    assert _FAMILIES == (
        "spin_echo", "gradient_echo", "balanced_ssfp", "inversion_recovery", "fast_spin_echo",
        "echo_planar", "spin_echo_planar",
    )  # fmt: skip
