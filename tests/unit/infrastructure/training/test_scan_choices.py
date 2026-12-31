"""Every draw of a family that offers lists of values can be written, fits its time and states it."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.training.scan_settings import ScanFamilySchema
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_limits import relative_sar, scan_seconds
from spectramr.infrastructure.training.scan_settings import PARAMS

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

FAMILIES = {
    "spin_echo": {"tr_ms": [50, 3000], "te_ms": [8, 60], "matrix": [16, 32], "slice_mm": [3, 5]},
    "gradient_echo": {
        "tr_ms": [10, 500], "te_ms": [2, 20], "flip_deg": [5, 60], "dwell_us": [10, 40],
    },
    "fast_spin_echo": {
        "tr_ms": [200, 4000], "te_ms": [8, 80], "ti_ms": [100, 1500], "echo_train": [4, 8],
        "echo_spacing_ms": [7, 10], "dwell_us": [5, 150], "refocus_deg": [120, 180],
    },
    "balanced_ssfp": {"tr_ms": [4, 12], "flip_deg": [20, 60], "dwell_us": [5, 10]},
    "echo_planar": {"tr_ms": [500, 3000], "te_ms": [10, 60], "dwell_us": [5]},
    "spin_echo_planar": {
        "tr_ms": [500, 3000], "te_ms": [30, 90], "dwell_us": [5], "flip_deg": [60, 90],
    },
}  # fmt: skip
SAR = 1.6e5


def _env(families: dict, **over):
    from spectramr.infrastructure.training.scan_settings_environment import SettingsEnvironment

    agent = agent_block(
        menu={n: {"scan": {"tr_ms": tr, "te_ms": 15}} for n, tr in (("t1w", 500), ("pdw", 4000))},
        actions="settings", settings={"families": families, "slots": 4},
        limits={"budget_s": 60, "sar_max": SAR}, **{"baselines": ["random", "fixed"], **over},
    )  # fmt: skip
    return SettingsEnvironment(twin_data(), agent, SeedPlan(master=1), torch.device("cpu"))


@pytest.mark.parametrize("family", list(FAMILIES))
def test_every_draw_can_be_written_within_the_time_and_the_ceiling(family: str) -> None:
    from spectramr.data.plane.datasets._scanner_twin_drawable import unplayable

    env, gen = _env({family: FAMILIES[family]}), torch.Generator().manual_seed(0)
    offered = env.ranges[family].offered
    assert env.offers.names == (*PARAMS, *offered)
    assert env.used_params.shape == (1, env.params)
    seen: dict[str, set] = {name: set() for name in offered}
    for _ in range(40):
        left = 5.0 + 55.0 * float(torch.rand((), generator=gen))
        values = env.values(family, "low", torch.rand(env.params, generator=gen).tolist(), left)
        if values is None:
            continue
        one = env.offers.variant("low", family, values)
        name = env._write(family, values)
        protocol = env.menu.config.protocols[name]
        assert scan_seconds(protocol, len(one.lines)) <= left + 1e-6
        assert relative_sar(protocol, 1.5, 3.0) <= SAR * (1 + 1e-9)
        for size in {one.matrix, 32}:
            thick = values.get("slice_mm", 5.0)
            assert unplayable(env.menu.scanner, "brain", name, thick, size) is None, values
        for key in offered:
            seen[key].add(values[key])
    assert seen == {k: set(v) for k, v in offered.items()}


def test_a_combination_that_cannot_be_played_is_not_offered() -> None:
    env = _env({"fast_spin_echo": FAMILIES["fast_spin_echo"]})
    pairs = {
        (v.chosen["dwell_us"], v.chosen["echo_spacing_ms"])
        for v in env.offers.variants["low", "fast_spin_echo"]
    }
    assert pairs == {(5, 7), (5, 10), (150, 10)}  # 7 ms are too short for samples of 150 us
    assert len(env.describe()["floors"]["fast_spin_echo"]) == 3 * 2 * 2


def test_a_value_that_no_scan_can_have_is_refused_by_name() -> None:
    train = FAMILIES["fast_spin_echo"]
    with pytest.raises(ValueError, match=r"fast_spin_echo\.echo_train \[7\] cannot be played"):
        _env({"fast_spin_echo": train | {"echo_train": [4, 7]}})
    with pytest.raises(ValueError, match=r"spin_echo\.matrix \[64\] is finer than the targets"):
        _env({"spin_echo": FAMILIES["spin_echo"] | {"matrix": [32, 64]}})


def test_the_observation_states_the_slice_and_its_noise() -> None:
    env = _env({"spin_echo": {"tr_ms": [500, 500], "te_ms": [20, 20], "slice_mm": [2.5, 5]}})
    episode = env.reset([("train", "brain/healthy", 0)] * 2, ["nominal"] * 2)
    env.step(episode, [0, 0], [[0.0] * env.params, [1.0] * env.params])
    vectors = env.observe(episode)["acquisition_vector"]
    assert vectors[:, 1, 7].tolist() == [2.5, 5.0] and vectors[0, 0, 7] == 5.0
    noise = episode.noise[:, 1]
    assert float(noise[0] / noise[1]) == pytest.approx(2.0, rel=1e-4)  # half the signal


def test_a_family_reads_only_its_own_settings() -> None:
    from spectramr.config.schemas.training.scan_settings import ScanSettingsSchema

    ScanSettingsSchema(families=FAMILIES)
    for family, wrong in (
        ("spin_echo", {"echo_train": [4]}), ("balanced_ssfp", {"te_ms": [2, 4]}),
        ("gradient_echo", {"te_ms": None}), ("fast_spin_echo", {"echo_spacing_ms": None}),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=family):
            ScanSettingsSchema(families={family: FAMILIES[family] | wrong})
    with pytest.raises(ValueError, match="distinct"):
        ScanFamilySchema(tr_ms=(10, 20), dwell_us=[5, 5])


def test_the_information_design_refuses_a_family_without_a_formula() -> None:
    with pytest.raises(ValueError, match=r"fisher_design has no signal formula for .*echo_planar"):
        _env({"echo_planar": FAMILIES["echo_planar"]}, baselines=["fisher_design"])
