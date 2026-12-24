"""The hub harvest reads only what runs wrote and resolves mirrored copies by recency."""

from __future__ import annotations

from pathlib import Path

from spectramr.infrastructure.reporting.hub.harvest import harvest


def _harvest(root: Path, out: Path) -> tuple[dict, dict]:
    stored: dict = {}
    index = harvest(root, out, lambda kind, key, payload: stored.setdefault((kind, key), payload))
    return index, stored


def test_runs_status_and_acquisition(campaigns: Path, tmp_path: Path) -> None:
    index, _ = _harvest(campaigns, tmp_path / "out")
    runs = {r["id"]: r for r in index["runs"]}
    assert runs["arm_r4"]["status"] == "success"
    assert (runs["arm_r4"]["R"], runs["arm_r4"]["pattern"]) == (4.0, "equispaced")
    # An undeclared pattern stays blank rather than guessed from the arm name.
    assert (runs["arm_r8"]["R"], runs["arm_r8"]["pattern"]) == (8.0, None)
    assert runs["arm_crash"]["status"] == "failed"
    assert runs["arm_crash"]["error"] == "CUDA out of memory"
    assert runs["arm_r4"]["gpu"] == "V100"
    assert runs["old_arm"]["kind"] == "archived"
    assert runs["smoke_arm"]["kind"] == "smoke"


def test_state_arm_without_folder_is_listed(campaigns: Path, tmp_path: Path) -> None:
    index, _ = _harvest(campaigns, tmp_path / "out")
    lost = next(r for r in index["runs"] if r["name"] == "arm_lost")
    assert lost["status"] == "not on disk (running)"


def test_mirrored_pass_newest_copy_wins(campaigns: Path, tmp_path: Path) -> None:
    index, stored = _harvest(campaigns, tmp_path / "out")
    r4 = [t for t in index["tests"] if t["run"] == "arm_r4"]
    assert len(r4) == 1
    assert r4[0]["metrics"]["psnr"] == 31.0
    assert r4[0]["copies"] == 2
    assert stored[("slices", r4[0]["key"])]["psnr"] == [29.5, 30.5]
    # The mirrored run is one run, not two.
    assert sum(r["id"] == "arm_r4" for r in index["runs"]) == 1


def test_curves_strip_val_prefix_and_drop_epoch(campaigns: Path, tmp_path: Path) -> None:
    index, stored = _harvest(campaigns, tmp_path / "out")
    key = next(r["key"] for r in index["runs"] if r["id"] == "arm_r4")
    curves = stored[("curves", key)]
    assert curves["train"] == {"iteration": [1.0, 2.0], "loss": [1.0, 0.5]}
    assert curves["val"]["psnr"] == [28.0]


def test_single_campaign_root(campaigns: Path, tmp_path: Path) -> None:
    index, _ = _harvest(campaigns / "camp_a", tmp_path / "out")
    assert {r["campaign"] for r in index["runs"]} == {"camp_a"}
    assert any(r["status"].startswith("not on disk") for r in index["runs"])


def test_metric_directions(campaigns: Path, tmp_path: Path) -> None:
    index, _ = _harvest(campaigns, tmp_path / "out")
    assert index["directions"]["psnr"] == "higher"
