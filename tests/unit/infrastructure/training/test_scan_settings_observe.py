"""Each patient's own setting is in the table row; a slot it did not reach is absent."""

from __future__ import annotations

import pytest
import torch

from .test_scan_settings_environment import PATIENTS, _env

pytest.importorskip("spectramr_io.pulseq")


def test_patients_keep_their_own_settings_and_padding() -> None:
    env = _env(scanners=("nominal",))
    episode = env.reset(PATIENTS, ["nominal"] * 2)
    env.step(episode, [0, env.stop], torch.full((2, env.params), 0.5).tolist())
    seen = env.observe(episode)
    assert seen["present"].tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert seen["acquisition_params"][1]["TR_ms"][0] != seen["acquisition_params"][1]["TR_ms"][1]
    assert not seen["observed_contrasts"][1, 1].any()
