"""``scripts/migrations/unify_prefetch_factor.py``: queue arms lose the line, plain arms keep it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "migrations" / "unify_prefetch_factor.py"
)
_spec = importlib.util.spec_from_file_location("unify_prefetch_factor", _SCRIPT)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)

HEAD = """\
config_version: '1.0'
model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
training: {training_mode: reconstruction, epochs: 1}
optimization: {optimizer_type: adam, learning_rate: 0.001}
logging: {log_dir: logs, tensorboard_enabled: false}
"""
SAMPLING = "  sampling: {patch_size: [16, 16, 1], samples_per_volume: 2, queue_length: 8}\n"
LOADER_TWO = """\
  loader:
    batch_size: 2
    # deeper prefetch hides decode latency
    prefetch_factor: 4
    num_workers: 4
"""
LOADER_ONLY = "  loader:\n    prefetch_factor: 4\n"
PLAIN_MODE = "  modes: {train: {sampler: {type: full}}}\n"


def _arm(tmp_path: Path, name: str, loader: str, extra: str = "") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(HEAD + "data:\n  dataset_type: synthetic\n" + SAMPLING + extra + loader)
    return path


def _run(tmp_path: Path, *argv: str) -> int:
    return mig.main(["--root", str(tmp_path), *argv])


def test_queue_arm_loses_the_line_and_keeps_its_comments_and_siblings(tmp_path: Path) -> None:
    path = _arm(tmp_path, "queue", LOADER_TWO)
    assert _run(tmp_path, "--apply") == 0
    text = path.read_text()
    assert "prefetch_factor" not in text and "deeper prefetch" not in text
    loader = yaml.safe_load(text)["data"]["loader"]
    assert loader == {"batch_size": 2, "num_workers": 4}


def test_an_emptied_loader_block_goes_whole(tmp_path: Path) -> None:
    path = _arm(tmp_path, "sole", LOADER_ONLY)
    assert _run(tmp_path, "--apply") == 0
    assert "loader" not in yaml.safe_load(path.read_text())["data"]


def test_planted_plain_route_arm_is_not_touched(tmp_path: Path) -> None:
    plain = _arm(tmp_path, "plain", LOADER_TWO, PLAIN_MODE)
    before = plain.read_text()
    assert _run(tmp_path, "--apply") == 0
    assert plain.read_text() == before


def test_dry_run_is_the_default_and_writes_nothing(tmp_path: Path, capsys) -> None:
    path = _arm(tmp_path, "queue", LOADER_TWO)
    before = path.read_text()
    assert _run(tmp_path) == 0
    assert path.read_text() == before
    assert "would drop 1" in capsys.readouterr().out


def test_second_apply_finds_nothing(tmp_path: Path, capsys) -> None:
    _arm(tmp_path, "queue", LOADER_TWO)
    _run(tmp_path, "--apply")
    capsys.readouterr()
    assert _run(tmp_path, "--apply") == 0
    assert "dropped 0" in capsys.readouterr().out


def test_flat_legacy_spelling_is_reported_not_dropped(tmp_path: Path, capsys) -> None:
    path = _arm(tmp_path, "legacy", "", "  max_prefetch: 4\n")
    before = path.read_text()
    assert _run(tmp_path, "--apply") == 1
    assert path.read_text() == before
    assert "legacy_flat_spelling: 1" in capsys.readouterr().out
