"""The EEG of a BOLD run: the recording, its parts and the task behind them. All data is SIMULATED."""

import json

import pytest
import torch

pytest.importorskip("spectramr_io.eeg_fmri", reason="needs a spectramr_io with EEG")

from tests.unit.data.plane.datasets.test__scanner_twin_series import DEVICES, N, T, _config, _item

EEG = {"rate_hz": 500.0, "channels": 4}


@pytest.mark.parametrize("device", DEVICES)
def test_the_recording_is_the_sum_of_its_parts_and_lies_beside_the_run(device):
    item = _item(_config({"eeg": EEG | {"noise_uv": 0.0}}), device=device)
    n = int(T * 2.0 * 500)
    for key in ("eeg_uv", "eeg_brain_uv", "eeg_gradient_uv", "eeg_pulse_uv"):
        assert item[key].shape == (4, n) and item[key].dtype == torch.float32, key
        assert item[key].device.type == device, key
    parts = item["eeg_brain_uv"] + item["eeg_gradient_uv"] + item["eeg_pulse_uv"]
    torch.testing.assert_close(item["eeg_uv"], parts)
    assert item["eeg_alpha_uv"].shape == item["eeg_r_waves"].shape == (n,)
    assert item["eeg_slice_onsets_s"].shape == (T,) and item["eeg_weights"].shape == (4,)
    assert 28 <= int(item["eeg_r_waves"].sum()) <= 41
    assert float(item["eeg_gradient_uv"].abs().amax()) > 50 * float(
        item["eeg_brain_uv"].abs().amax()
    )
    assert item["input"].shape == (T, N, N)


def test_the_run_is_that_of_a_config_without_it():
    plain, item = _item(_config()), _item(_config({"eeg": EEG}))
    assert not [k for k in plain if k.startswith("eeg")]
    for key, value in plain.items():
        assert torch.equal(value, item[key]) if torch.is_tensor(value) else value == item[key], key


def test_the_rhythm_falls_while_the_task_is_on():
    calm = {"alpha_spread": 0.0, "suppression": 0.5, "alpha_uv": 20.0}
    alpha = _item(_config({"eeg": EEG | calm}))["eeg_alpha_uv"]
    # Blocks of 8 s, the first after 8 s.
    seconds = torch.arange(len(alpha)) / 500.0
    on = ((seconds // 8) % 2 == 1) & (seconds % 8 > 1) & (seconds % 8 < 7)
    off = ((seconds // 8) % 2 == 0) & (seconds % 8 > 1) & (seconds % 8 < 7)
    assert float(alpha[off].mean()) == pytest.approx(20.0, rel=0.02)
    assert float(alpha[on].mean()) == pytest.approx(10.0, rel=0.05)


def test_a_range_is_drawn_per_run_and_stated():
    config = _config({"eeg": EEG | {"alpha_uv": [10.0, 40.0]}})
    drawn = [json.loads(_item(config, item_seed=s)["metadata"]["eeg"]) for s in (5, 5, 6)]
    assert drawn[0] == drawn[1]
    assert drawn[0]["alpha_uv"] != drawn[2]["alpha_uv"] and drawn[0]["rr_ms"] != drawn[2]["rr_ms"]
    assert all(10 <= d["alpha_uv"] <= 40 and 800 <= d["rr_ms"] <= 1100 for d in drawn)
