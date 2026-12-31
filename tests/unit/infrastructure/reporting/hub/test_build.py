"""The hub writes one index, its assets, and home, campaign, run and report pages."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from spectramr.infrastructure.reporting.hub import build_hub, build_run_page
from spectramr.infrastructure.reporting.hub.pages import DATA, SCRIPTS


def _index(out: Path) -> dict:
    text = (out / DATA / "index.js").read_text()
    return json.loads(text[len("window.XINDEX=") : -1])


def test_build_writes_index_assets_and_pages(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    home = build_hub(campaigns, out)
    assert home == out / "index.html"
    index = _index(out)
    assert {"runs", "tests", "directions", "palette", "campaigns", "reports"} <= index.keys()
    for name in (*SCRIPTS, "hub.css", "plotly.min.js"):
        assert (out / "_assets" / name).exists(), name
    assert (out / index["campaigns"]["camp_a"]["page"]).exists()
    assert (out / "reports.html").exists()
    assert (out / index["reports"][0]["page"]).exists()
    r4 = next(r for r in index["runs"] if r["id"] == "arm_r4")
    assert (out / r4["page"]).exists()
    assert r4["figs"][0][0] == "fig_1_2_learning_curves"
    # The index is written once, not embedded in every page.
    assert "window.XINDEX=" not in home.read_text()


def test_run_page_names_are_stable(campaigns: Path, tmp_path: Path) -> None:
    first = {r["id"]: r["page"] for r in _index_of(campaigns, tmp_path / "a")["runs"]}
    (campaigns / "camp_a" / "arm_r0").mkdir()
    (campaigns / "camp_a" / "arm_r0" / "run_summary.json").write_text('{"run_id": "arm_r0"}')
    second = {r["id"]: r["page"] for r in _index_of(campaigns, tmp_path / "b")["runs"]}
    assert all(second[k] == v for k, v in first.items())


def _index_of(root: Path, out: Path) -> dict:
    build_hub(root, out, run_pages=False)
    return _index(out)


def test_rebuild_replaces_only_its_own_data(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    (out / "data").mkdir(parents=True)
    (out / "data" / "keep.txt").write_text("not ours")
    build_hub(campaigns, out, run_pages=False)
    stale = out / DATA / "stale.js"
    stale.write_text("x")
    build_hub(campaigns, out, run_pages=False)
    assert not stale.exists()
    assert (out / "data" / "keep.txt").exists()


def test_links_are_relative_to_the_hub_root(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    build_hub(campaigns, out, run_pages=False)
    run = next(r for r in _index(out)["runs"] if r["id"] == "arm_r4")
    assert (out / run["dir"]).resolve() == (campaigns / "camp_a" / "arm_r4").resolve()


def test_build_run_page_over_one_run(campaigns: Path, tmp_path: Path) -> None:
    run = campaigns / "camp_a" / "arm_r4"
    page = build_run_page(run, tmp_path / "hub")
    assert page.parent.name == "run" and page.exists()
    runs = _index(tmp_path / "hub")["runs"]
    assert [r["id"] for r in runs] == ["arm_r4"]


def test_index_carries_metric_specs_and_pairing(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    build_hub(campaigns, out, run_pages=False)
    index = _index(out)
    assert index["metrics"]["psnr"]["unit"] == "dB"
    assert index["headline"] == ["psnr", "ssim"]
    camp = index["campaigns"]["camp_a"]
    # One scored subject is no comparison: the payload says so rather than claiming a result.
    payload = (out / DATA / f"{camp['paired']}.js").read_text()
    assert "fewer than two scored subjects" in payload
    assert camp["tally"] == {"inference": {}}


def test_untested_runs_still_label_their_curves(campaigns: Path, tmp_path: Path) -> None:
    root = tmp_path / "runs"
    (root / "camp").mkdir(parents=True)
    skip = shutil.ignore_patterns("inference*")
    shutil.copytree(campaigns / "camp_a" / "arm_r4", root / "camp" / "arm", ignore=skip)
    build_hub(root, tmp_path / "hub", run_pages=False)
    index = _index(tmp_path / "hub")
    # Curve metrics have labels; they are not offered as test scores.
    assert index["metrics"]["psnr"]["label"] == "PSNR"
    assert (index["directions"], index["headline"]) == ({}, [])
