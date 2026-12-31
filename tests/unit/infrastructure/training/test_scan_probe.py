"""A settings policy on a scanner with errors: what cannot be played is refused at the start."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import SeedPlan

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

ERRORS = {
    "gradient_delay_us": (3.0, 3.0, 0.0),
    "eddy": [(0.005, 10.0)],
    "draw": {"clean_share": 0.9, "scales": {"brain": {"delay": (0, 2), "eddy": (0, 2)}}},
}


def _env(tr_ms: list, errors: dict | None = ERRORS, **twin):
    from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
    from spectramr.infrastructure.training.scan_settings_environment import SettingsEnvironment

    data = twin_data().model_dump(exclude_unset=True)
    data["scanners"]["low"]["errors"] = errors
    family = {"tr_ms": tr_ms, "te_ms": [3, 10], "flip_deg": [5, 60]}
    agent = agent_block(
        menu={n: {"scan": {"tr_ms": tr, "te_ms": 15}} for n, tr in (("t1w", 500), ("pdw", 4000))},
        actions="settings",
        settings={"families": {"gradient_echo": family}, "slots": 4}, baselines=["random", "fixed"],
        limits={"budget_s": 60}, scanners=["nominal", "low"],
    )  # fmt: skip
    config = ScannerTwinConfigSchema.model_validate(data | twin)
    return SettingsEnvironment(config, agent, SeedPlan(master=1), torch.device("cpu"))


def test_ranges_that_can_be_played_are_tried_on_the_scanner_with_errors_alone() -> None:
    env = _env([300, 1000])
    # Two echo times and three flip angles, whether the patient's own draw is clean or not.
    assert env.probed == 6 == env.describe()["probed"]
    clean = _env([20, 1000], errors=None)
    assert clean.probed == 0 and "probed" not in clean.describe()


def test_the_menu_and_the_ends_of_the_ranges_are_held_to_the_limits_of_a_sequence() -> None:
    pytest.importorskip("spectramr_io.sequence_limits")
    with pytest.raises(ValueError, match=r"protocols\.\w+: .*b1_ut"):  # the spin echo of the menu
        _env([20, 1000], errors=None, sequence_limits={"b1_ut": 1})
    # The exposure of 60 degrees every 20 ms is beyond what every row of the menu asks.
    limits = {"b1rms_ut": 0.7}
    assert _env([300, 1000], errors=None, sequence_limits=limits)
    with pytest.raises(ValueError, match=r"families\.gradient_echo: .*b1rms_ut.*narrow its ranges"):
        _env([20, 1000], errors=None, sequence_limits=limits)


def test_a_setting_that_needs_too_many_states_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"families\.gradient_echo: \{.*'tr_ms': .*'low'.*states"):
        _env([12, 1000])


def test_a_setting_refused_in_an_episode_stops_it_by_name(monkeypatch) -> None:
    env = _env([300, 1000])
    episode = env.reset([("train", "brain/tumour", 1)], [None])
    env.step(episode, [env.stop + 2])  # the scanner with errors, and the localiser on it

    def refuse(*_, **__):
        raise ValueError("off by 1.2e-03")

    monkeypatch.setattr(env.menu.scanner, "acquire", refuse)
    with pytest.raises(
        ValueError, match=r"gradient_echo \{.*'tr_ms'.*brain/tumour.*'low'.*1.2e-03"
    ):
        env.step(episode, [0], [[0.5] * env.params])
