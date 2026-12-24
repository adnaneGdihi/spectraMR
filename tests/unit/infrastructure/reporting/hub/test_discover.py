"""A hub root is a run, a campaign or a folder of campaigns, and each resolves differently."""

from __future__ import annotations

from pathlib import Path

from spectramr.infrastructure.reporting.hub.discover import (
    campaign_kind,
    read_json,
    stale_state_rows,
)
from spectramr.infrastructure.reporting.hub.discover import campaigns as campaigns_of


def test_campaign_kinds() -> None:
    assert campaign_kind("camp_a") == "current"
    assert campaign_kind("camp_a_cancelled_1") == "archived"
    assert campaign_kind("camp_a_prev_20261111") == "archived"
    assert campaign_kind("debug_smoke_test") == "smoke"


def test_tree_lists_top_level_then_mirror(campaigns: Path) -> None:
    found = [(name, primary) for name, _d, _r, primary in campaigns_of(campaigns)]
    assert found[0] == ("camp_a", True)
    assert ("camp_a", False) in found
    assert all(name != "campaigns" for name, _ in found)


def test_single_campaign_root(campaigns: Path) -> None:
    [(name, _d, runs, primary)] = campaigns_of(campaigns / "camp_a")
    assert (name, primary) == ("camp_a", True)
    assert sorted(r.name for r in runs) == ["arm_crash", "arm_r4", "arm_r8"]


def test_single_run_root_is_not_its_inference_folder(campaigns: Path) -> None:
    run = campaigns / "camp_a" / "arm_r4"
    [(name, _d, runs, primary)] = campaigns_of(run)
    assert (name, runs, primary) == ("camp_a", [run], False)


def test_stale_state_rows(campaigns: Path) -> None:
    rows = stale_state_rows(campaigns / "camp_a", "camp_a", {"arm_r4", "arm_r8", "arm_crash"})
    assert [(r["name"], r["status"]) for r in rows] == [("arm_lost", "not on disk (running)")]


def test_read_json_tolerates_missing_and_broken(tmp_path: Path) -> None:
    assert read_json(tmp_path / "missing.json") == {}
    (tmp_path / "bad.json").write_text("{")
    assert read_json(tmp_path / "bad.json") == {}
    (tmp_path / "list.json").write_text("[1]")
    assert read_json(tmp_path / "list.json") == {}
