"""Comparison and contrast folders under a campaign, as hub report pages.

``report --compare`` writes ``<campaign>/comparison*/`` and ``report --contrasts`` writes
``<campaign>/contrasts/<name>/``; both carry ``data/metrics_long.csv``. The page reads only
those files. Figures are linked in place: no preview is written into the source tree.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spectramr.infrastructure.reporting.dashboard.figure_index import (
    FAMILIES,
    OTHER,
    caption,
    family,
)
from spectramr.infrastructure.reporting.dashboard.shell import Section, esc, rel

from .comparison_sections import (
    contrast_sections,
    contrast_title,
    downloads,
    figure_ids,
    metric_sections,
    read_long,
)
from .discover import read_json

_OLDER = re.compile(r"_prev_|_old|\.old")


def report_page_name(campaign: str, folder: Path) -> str:
    tag = folder.name if folder.parent.name != "contrasts" else f"contrast-{folder.name}"
    return f"report/{re.sub(r'[^A-Za-z0-9._-]+', '_', f'{campaign}--{tag}')}.html"


def find_reports(campaign_dirs: list[tuple[str, Path]]) -> list[dict]:
    """One entry per comparison or contrast folder that holds ``data/metrics_long.csv``."""
    out = []
    for campaign, cdir in campaign_dirs:
        folders = sorted(p for p in cdir.glob("comparison*") if p.is_dir())
        folders += sorted(p.parent for p in cdir.glob("contrasts/*/contrast.json"))
        for f in folders:
            long_path = f / "data" / "metrics_long.csv"
            if not long_path.exists():
                continue
            contrast = read_json(f / "contrast.json").get("contrast", {})
            arms = pd.read_csv(long_path, usecols=["arm"])["arm"].nunique()
            out.append(
                {
                    "campaign": campaign,
                    "folder": f,
                    "kind": "contrast" if contrast else "comparison",
                    "title": contrast_title(contrast) or f.name.replace("_", " "),
                    "older": bool(_OLDER.search(f.name)),
                    "arms": int(arms),
                    "page": report_page_name(campaign, f),
                }
            )
    return out


def _figures(folder: Path, page: Path) -> list[Section]:
    """Figures by family, each family collapsed so its PNGs load only when opened."""
    groups: dict[str, list[str]] = {}
    for fid in figure_ids(folder):
        groups.setdefault(family(fid), []).append(fid)
    blocks = []
    for i, fam in enumerate([name for name, _ in FAMILIES] + [OTHER]):
        tiles = []
        for fid in groups.get(fam, []):
            png = folder / "figures" / f"{fid}.png"
            if png.exists():
                tiles.append(
                    f"<figure><a href='{esc(rel(png, page))}'><img loading='lazy' "
                    f"src='{esc(rel(png, page))}' alt='{esc(caption(fid))}'></a>"
                    f"<figcaption><span>{esc(caption(fid))}</span></figcaption></figure>"
                )
        if tiles:
            blocks.append(
                f"<details class='x-fam'{' open' if i == 0 else ''}><summary>{esc(fam)} "
                f"<span class='meta'>{len(tiles)}</span></summary>"
                f"<div class='gallery'>{''.join(tiles)}</div></details>"
            )
    return [Section("figures", "Figures", "".join(blocks))] if blocks else []


def report_sections(entry: dict, page: Path, baseline: str | None) -> list[Section]:
    folder: Path = entry["folder"]
    long_df = read_long(folder)
    sections: list[Section] = []
    if entry["kind"] == "contrast":
        c = read_json(folder / "contrast.json").get("contrast", {})
        baseline = c.get("baseline") or baseline
        sections += contrast_sections(folder, long_df)
    sections += metric_sections(long_df, baseline)
    sections += _figures(folder, page)
    files = downloads(folder, page)
    if files:
        sections.append(Section("files", "Data and tables", files))
    return sections


def provenance(folder: Path) -> dict[str, str | None]:
    p = read_json(folder / "report_manifest.json").get("provenance", {})
    return {
        "Commit": (p.get("git_commit") or "")[:10] + ("*" if p.get("git_dirty") else ""),
        "Data": p.get("dataset_version"),
        "Written": (p.get("timestamp_utc") or "")[:16].replace("T", " "),
    }


def listing(entries: list[dict]) -> str:
    """The reports index: one list per campaign, older copies marked."""
    if not entries:
        return (
            "<p class='x-empty'>No campaign here has a comparison yet. Write one with "
            "<code>spectramr report --compare -e &lt;campaign&gt;</code>, then rebuild the hub.</p>"
        )
    by: dict[str, list[dict]] = {}
    for e in entries:
        by.setdefault(e["campaign"], []).append(e)
    out = []
    for campaign, items in sorted(by.items()):
        rows = "".join(
            f"<li><a href='{esc(e['page'])}'>{esc(e['title'])}</a> "
            f"<span class='meta'>{e['kind']}, {e['arms']} arms"
            f"{', an older copy' if e['older'] else ''}</span></li>"
            for e in sorted(items, key=lambda e: (e["older"], e["kind"], e["title"]))
        )
        out.append(f"<h3>{esc(campaign)}</h3><ul class='x-reports'>{rows}</ul>")
    return "".join(out)


def entries_json(entries: list[dict]) -> list[dict]:
    """The report list without paths, for the page index."""
    return [{k: v for k, v in e.items() if k != "folder"} for e in entries]
