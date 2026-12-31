"""The command line of the scan replay."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.scan_folder import numbered, sequence_text, write_folder

FOLDER = Path(__file__).resolve().parents[3] / "scripts" / "data" / "scanner_twin"


SPEC = importlib.util.spec_from_file_location("replay_scan", FOLDER / "replay_scan.py")
assert SPEC is not None and SPEC.loader is not None
script = importlib.util.module_from_spec(SPEC)
sys.modules["replay_scan"] = script
SPEC.loader.exec_module(script)


def test_replay_writes_both_sides_and_says_what_is_missing(tmp_path, capsys):
    folder = write_folder(tmp_path / "scan", numbered(), sequence_text(), stated_t=5e4)
    out = script.main(
        ["--scan", str(folder), "--phantom", "disc", "--out", str(tmp_path / "out"), "--seed", "3",
         "--device", "cpu", "--slice-profile", "small_tip", "--min-amplitude", "0.001"]
    )  # fmt: skip
    arrays = np.load(out / "replay.npz")
    assert arrays["measured_kspace"].shape == arrays["simulated_kspace"].shape == (1, 1, 8, 8)
    assert (out / "replay.png").stat().st_size > 10_000
    stamp = json.loads((out / "replay.json").read_text())
    assert stamp["status"].startswith("SIMULATED") and stamp["measured"]["object"] == "phantom"
    options = stamp["simulated"]["options"]
    assert (options["slice_profile"], options["min_amplitude"]) == ("small_tip", 0.001)
    assert stamp["simulated"]["seed"] == 3 and len(stamp["measured"]["sha256"]) == 3
    said = capsys.readouterr().out
    assert "measured object: phantom" in said and "files disagree on field" in said
    for line in stamp["not_modelled"]:
        assert f"not modelled: {line}" in said
    assert "concomitant is off" in said and "slice_profile is uniform" not in said


def test_replay_needs_one_named_object(tmp_path):
    base = ["--scan", str(tmp_path), "--out", str(tmp_path), "--seed", "1"]
    for extra in ([], ["--phantom", "disc", "--patient", "brain", "healthy"]):
        with pytest.raises(SystemExit):
            script.main([*base, *extra])
