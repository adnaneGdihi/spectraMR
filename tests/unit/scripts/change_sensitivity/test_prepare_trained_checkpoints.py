"""The run is only read: the converted copy gets the checkpoint and every provenance file."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.repo_scripts import load_script_module

script = load_script_module(
    "scripts/change_sensitivity/prepare_trained_checkpoints.py", "prepare_trained_checkpoints"
)


def test_the_original_is_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "arm"
    (run / "checkpoints").mkdir(parents=True)
    names = ("checkpoints/best.safetensors", "resolved_config.json", "provenance.json")
    for name in (*names, "provenance_run_1.json"):
        (run / name).write_text(name)
    monkeypatch.setattr(
        script,
        "convert_v1_to_v2",
        lambda d: (d / "checkpoints/best.safetensors").write_text("converted"),
    )
    made = script.prepare(run, tmp_path / "out")
    assert made.read_text() == "converted"
    assert (run / names[0]).read_text() == names[0]
    assert (made.parents[1] / "provenance_run_1.json").is_file()
