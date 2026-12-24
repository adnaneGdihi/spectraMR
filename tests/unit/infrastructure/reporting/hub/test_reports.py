"""Comparison folders become hub report pages; a tree without one says how to write one."""

from __future__ import annotations

from pathlib import Path

from spectramr.infrastructure.reporting.hub.reports import (
    find_reports,
    listing,
    report_page_name,
    report_sections,
)


def test_find_reports_reads_arms_and_marks_older(campaigns: Path) -> None:
    cdir = campaigns / "camp_a"
    older = cdir / "comparison_prev_20261112" / "data"
    older.mkdir(parents=True)
    (older / "metrics_long.csv").write_text("arm,phase,metric,mean\na,test,psnr,1\n")
    found = {e["folder"].name: e for e in find_reports([("camp_a", cdir)])}
    assert found["comparison"]["arms"] == 2 and not found["comparison"]["older"]
    assert found["comparison_prev_20261112"]["older"]
    assert found["comparison"]["page"] == "report/camp_a--comparison.html"


def test_contrast_page_name_is_distinct() -> None:
    assert (
        report_page_name("c", Path("/x/contrasts/a__vs__b")) == "report/c--contrast-a__vs__b.html"
    )


def test_listing_empty_state_says_what_to_run() -> None:
    assert "report --compare" in listing([])


def test_report_sections_link_figures_without_previews(campaigns: Path, tmp_path: Path) -> None:
    folder = campaigns / "camp_a" / "comparison"
    (folder / "figures").mkdir()
    (folder / "figures" / "cmp_rank.png").write_bytes(b"x")
    [entry] = find_reports([("camp_a", campaigns / "camp_a")])
    sections = report_sections(entry, tmp_path / "report" / "p.html", None)
    figs = next(s for s in sections if s.id == "figures")
    assert "cmp_rank.png" in figs.body
    assert not (folder / "figures" / "_preview").exists()
