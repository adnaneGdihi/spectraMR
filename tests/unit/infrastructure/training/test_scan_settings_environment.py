"""Free settings on the simulated brain: the limits hold over random actions, a seed repeats its
episode, the same setting is averaged into one slot."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import SeedPlan

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

PATIENTS = [("train", "brain/healthy", 0), ("train", "brain/tumour", 1)]
FAMILIES = {
    "spin_echo": {"tr_ms": [50, 5000], "te_ms": [5, 150], "b_value": [0, 1000], "averages": [1, 4]},
    "gradient_echo": {"tr_ms": [10, 1000], "te_ms": [2, 40], "flip_deg": [5, 90]},
}
MENU = {"t1w": {"scan": {"tr_ms": 500, "te_ms": 15}}, "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}}}


def _env(seed: int = 1, scanners: tuple = ("nominal", "low"), families: dict = FAMILIES):
    from spectramr.infrastructure.training.scan_settings_environment import SettingsEnvironment

    agent = agent_block(
        menu=MENU, actions="settings", settings={"families": families, "slots": 6},
        baselines=["random", "fixed"], limits={"budget_s": 60, "sar_max": 2e5},
        scanners=list(scanners),
    )  # fmt: skip
    return SettingsEnvironment(twin_data(), agent, SeedPlan(master=seed), torch.device("cpu"))


def _play(env, seed: int) -> tuple:
    gen = torch.Generator().manual_seed(seed)
    episode = env.reset(PATIENTS, [None] * 2)
    while not all(episode.done):
        valid = env.valid(episode)[:, : env.actions]
        valid[:, env.stop] &= ~valid[:, : env.stop].any(1)
        valid[:, env.stop] |= ~valid.any(1)
        action = (torch.rand(valid.shape, generator=gen) * valid + valid).argmax(1)
        env.step(episode, action.tolist(), torch.rand((2, env.params), generator=gen).tolist())
        assert max(episode.used) <= 60 + 1e-6
    return episode, env.observe(episode)


def test_random_settings_stay_inside_the_limits_and_a_seed_repeats_them() -> None:
    env = _env()
    for trial in range(3):
        episode, observation = _play(env, trial)  # step() raises on a scan over a limit
    other_episode, other = _play(_env(), 2)
    assert other_episode.used == episode.used
    for key in ("observed_contrasts", "contrast_kspace", "acquisition_vector", "scale"):
        torch.testing.assert_close(observation[key], other[key], rtol=0, atol=0)
    assert not torch.equal(
        _play(_env(seed=2), 2)[1]["contrast_kspace"], observation["contrast_kspace"]
    )
    row = observation["acquisition_params"][1]
    assert row["TR_ms"].shape == (2,) and row["averages"].shape == (2,)


def test_the_action_columns_are_families_stop_scanners_then_menu_rows() -> None:
    env = _env()
    assert (env.actions, env.stop, env.total) == (5, 2, 7)
    episode = env.reset(PATIENTS, [None] * 2)
    assert env.valid(episode).tolist() == [[False, False, False, True, True, False, False]] * 2


def test_repeating_a_row_of_the_fixed_baseline_averages_one_slot() -> None:
    env = _env(scanners=("nominal",))
    episode = env.reset(PATIENTS[:1], ["nominal"])
    once = float(env.observe(episode)["acquisition_vector"][0, 0, 10])
    env.step(episode, [env.actions + env.menu.localiser])
    twice = env.observe(episode)
    assert twice["present"].tolist() == [[1.0]]
    assert float(twice["acquisition_vector"][0, 0, 10]) == pytest.approx(once / 2**0.5, rel=0.05)
    env.step(episode, [env.actions + 1], [[0.5] * env.params])  # 32 s of the 60 s budget
    with pytest.raises(ValueError, match="masked"):
        env.step(episode, [env.actions + 1], [[0.5] * env.params])


def test_a_reused_setting_is_the_last_to_be_dropped() -> None:
    env = _env()
    env._kept = 4
    values = [{"tr_ms": 1000.0 + i, "te_ms": 20.0} for i in range(8)]
    first = env._write("spin_echo", values[0])
    for other in values[1:]:
        env._write("spin_echo", other)
        assert env._write("spin_echo", values[0]) == first
        assert first in env.menu.config.protocols
    assert len(env._written) == 4


def test_a_policy_repeating_one_scan_ends_at_max_scans() -> None:
    env = _env(scanners=("nominal",))
    env.max_scans = 3
    episode = env.reset(PATIENTS[:1], ["nominal"])
    shortest = [[0.0] * env.params]
    while env.valid(episode)[0, : env.stop].any():
        env.step(episode, [env.families.index("gradient_echo")], shortest)
    assert sum(episode.takes[0]) == 3 and env.longest_episode < 100


def test_the_record_names_the_families_and_rows_assumed_perfectly_spoiled() -> None:
    assert "ideal_spoiling" not in _env().describe()
    families = {**FAMILIES, "spin_echo": {**FAMILIES["spin_echo"], "ideal_spoiling": True}}
    env = _env(families=families)
    assert env.describe()["ideal_spoiling"]["protocols"] == ["spin_echo"]
    name = env._write("spin_echo", {"tr_ms": 300.0, "te_ms": 20.0})
    assert env.menu.config.protocols[name].ideal_spoiling


def test_without_a_scan_limit_the_time_alone_bounds_the_episode() -> None:
    env = _env(scanners=("nominal",))
    env.max_scans = None
    rows = int(env.menu.limits.budget_s // env.menu.min_seconds)
    assert env.longest_episode == rows + 1 + env.menu.choose
