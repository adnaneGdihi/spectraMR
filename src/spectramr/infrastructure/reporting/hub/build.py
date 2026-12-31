"""Build the campaign hub: home, campaign, run and report pages over one tree of outputs.

Entry points: ``spectramr report --dashboard -e <run, campaign or campaigns root>
[--out-root DIR]`` and :func:`build_run_page` (the end-of-run hook). The source tree is
written only when no separate output directory is given.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from spectramr.core.design_tokens import (
    CATEGORICAL,
    CATEGORICAL_DARK,
    ORDINAL_BANDS,
    ORDINAL_BANDS_DARK,
    OVERFLOW,
)
from spectramr.infrastructure.reporting.dashboard.shell import (
    Section,
    esc,
    render_page,
    write_plotly_asset,
)

from .design import designs
from .discover import campaigns
from .harvest import harvest, relpath
from .interactive import interactive_sections
from .metric_specs import HEADLINE
from .mlflow_sync import IDS
from .pages import ASSETS, CAMPAIGN, DATA, HOME, RUN, SCRIPTS, write_page
from .paired import compare_campaign, tally
from .reports import entries_json, find_reports, listing, provenance, report_sections
from .run_assets import run_assets

HERE = Path(__file__).resolve().parent / "assets"
MLFLOW_UI = "http://127.0.0.1:5000"  # where `mlflow ui` listens by default


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=HERE,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def campaign_page_name(campaign: str) -> str:
    return f"campaign/{re.sub(r'[^A-Za-z0-9._-]+', '_', campaign)}.html"


def _write_data(out: Path) -> Callable[[str, str, dict], None]:
    data_dir = out / DATA
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    def sink(kind: str, key: str, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        (data_dir / f"{key}.js").write_text(f"window.XLOAD('{kind}','{key}',{body});")

    return sink


def _assets(out: Path) -> None:
    if write_plotly_asset(out / ASSETS) is None:
        raise SystemExit("plotly is required for the campaign hub; pip install plotly")
    for name in (*SCRIPTS, "hub.css"):
        shutil.copyfile(HERE / name, out / ASSETS / name)


def build_hub(root: Path, out: Path, *, run_pages: bool = True, interactive: bool = True) -> Path:
    """Write the hub over the run(s) or campaign(s) under ``root`` into ``out``; return home.

    ``interactive`` (``reporting.interactive``) adds the per-case plotly views to run pages.
    """
    root, out = root.resolve(), out.resolve()
    sink = _write_data(out)
    index = harvest(root, out, sink)
    index["headline"] = [m for m in HEADLINE if m in index["directions"]]
    index["palette"] = {"light": CATEGORICAL, "dark": CATEGORICAL_DARK, "overflow": OVERFLOW}
    index["bands"] = {"light": ORDINAL_BANDS, "dark": ORDINAL_BANDS_DARK}
    found = [(name, cdir) for name, cdir, _runs, primary in campaigns(root) if primary]
    reports = find_reports(found)
    index["campaigns"] = designs(root, index["runs"], out)
    for name, meta in index["campaigns"].items():
        meta["page"] = campaign_page_name(name)
        meta["reports"] = [e["page"] for e in reports if e["campaign"] == name]
    index["reports"] = entries_json(reports)
    _compare(index, out, sink)
    assets, captions = {}, {}
    for r in index["runs"]:
        if r.get("dir"):
            assets[r["id"]] = run_assets(out / r["dir"], out)
            r["figs"] = [[f["id"], f["png"]] for f in assets[r["id"]]["figures"]]
            captions.update({f["id"]: f["caption"] for f in assets[r["id"]]["figures"]})
    index["captions"] = captions
    if (out / IDS).exists():  # written by --sync-mlflow; without it the MLflow links stay hidden
        index["mlflow"] = {**json.loads((out / IDS).read_text()), "ui": MLFLOW_UI}
    _assets(out)
    (out / DATA / "index.js").write_text(
        "window.XINDEX=" + json.dumps(index, separators=(",", ":"), allow_nan=False) + ";"
    )
    prov = {"Source": root, "Generated": datetime.now().strftime("%Y-%m-%d %H:%M")}
    prov["Code"] = _git_sha()
    home = write_page(
        out,
        "index.html",
        title="Campaign hub",
        blocks=HOME,
        xpage={"kind": "home"},
        lede=f"{len(index['runs'])} runs and {len(index['tests'])} test evaluations. Open a "
        "campaign for its design and figures, or the reports for comparisons. Archived "
        "(cancelled, .old, acs20, prefix, prev) and smoke campaigns are hidden until you show "
        "them in the filter bar.",
        provenance=prov,
        crumbs=(("Campaigns", None),),
        extra=[
            Section(
                "reports",
                "Reports and comparisons",
                f"<p>{len(reports)} comparisons and contrasts written by spectramr report. "
                f"<a href='{esc('reports.html')}'>Open the reports</a></p>",
            )
        ],
    )
    home_crumb = ("Campaigns", "../index.html")
    for name, meta in index["campaigns"].items():
        write_page(
            out,
            meta["page"],
            title=name,
            blocks=CAMPAIGN,
            xpage={"kind": "campaign", "campaign": name},
            titles={"overview": "Runs at a glance", "runs": "Every run"},
            crumbs=(home_crumb, (name, None)),
            provenance=prov,
        )
    if run_pages:
        for r in index["runs"]:
            if not r.get("dir"):
                continue
            camp = index["campaigns"].get(r["campaign"], {})
            write_page(
                out,
                r["page"],
                title=r["name"],
                blocks=RUN,
                xpage={
                    "kind": "run",
                    "run": r["id"],
                    "folder": str((out / r["dir"]).resolve()),
                    "assets": assets[r["id"]],
                },
                crumbs=(
                    home_crumb,
                    (r["campaign"], "../" + camp.get("page", "")),
                    (r["name"], None),
                ),
                provenance={"Run id": r["id"], "Folder": (out / r["dir"]).resolve()},
                filters=False,
                extra=interactive_sections((out / r["dir"]).resolve()) if interactive else [],
            )
    _reports(out, reports, index, prov, found)
    return home


def _compare(index: dict, out: Path, sink: Callable[[str, str, dict], None]) -> None:
    """Pair every campaign's arms with their baselines; the rows load only where they are read."""
    for i, (name, meta) in enumerate(index["campaigns"].items()):
        members = [r for r in index["runs"] if r["campaign"] == name]
        folders = compare_campaign(members, index["tests"], meta["ref"], out)
        meta["tally"] = {v: tally(c["rows"]) for v, c in folders.items()}
        if folders:
            meta["paired"] = f"p{i}"
            sink("paired", meta["paired"], folders)


def _reports(
    out: Path, reports: list[dict], index: dict, prov: dict, found: list[tuple[str, Path]]
) -> None:
    plotly = out / ASSETS / "plotly.min.js"
    render_page(
        out / "reports.html",
        title="Reports and comparisons",
        lede="Every comparison and contrast the campaigns wrote with spectramr report.",
        sections=[
            Section("reports", "Comparisons and contrasts", listing(reports)),
            *_more_pages(out, found),
            _tracking(index),
        ],
        crumbs=(("Campaigns", "index.html"), ("Reports", None)),
        provenance=prov,
        assets=out / ASSETS,
    )
    for e in reports:
        page = out / e["page"]
        baseline = next(iter(index["campaigns"].get(e["campaign"], {}).get("baselines", [])), None)
        base_name = next((r["name"] for r in index["runs"] if r["id"] == baseline), None)
        render_page(
            page,
            title=e["title"],
            lede=f"{e['kind'].capitalize()} in {e['campaign']}, {e['arms']} arms.",
            sections=report_sections(e, page, base_name) or [Section("empty", "No results", "")],
            crumbs=(
                ("Campaigns", "../index.html"),
                ("Reports", "../reports.html"),
                (e["title"], None),
            ),
            provenance=provenance(e["folder"]),
            plotly_js=plotly,
            assets=out / ASSETS,
        )


def _more_pages(out: Path, found: list[tuple[str, Path]]) -> list[Section]:
    """The figure catalog and any sim2rank pages a campaign folder holds, linked in place."""
    items = []
    for name, cdir in found:
        for p in [*cdir.glob("catalog/catalog.html"), *cdir.glob("sim2rank/**/*.html")]:
            label = "Figure catalog" if p.name == "catalog.html" else f"Sim2Rank: {p.stem}"
            items.append(
                f"<li><a href='{esc(relpath(p, out))}'>{esc(label)}</a> "
                f"<span class='meta'>{esc(name)}</span></li>"
            )
    if not items:
        return []
    return [Section("more", "More pages", f"<ul class='x-reports'>{''.join(items)}</ul>")]


def _tracking(index: dict) -> Section:
    m = index.get("mlflow")
    if not m:
        body = (
            "<p>Runs are not in MLflow yet. Load them with <code>spectramr report -e &lt;root&gt; "
            "--dashboard --sync-mlflow --out-root &lt;this folder&gt;</code> (needs "
            "<code>pip install 'spectramr[tracking]'</code>); the run and campaign pages then "
            "link to MLflow's compare, parameter and image-slider views.</p>"
        )
    else:
        body = (
            f"<p>{len(m['runs'])} runs in {len(m['experiments'])} MLflow experiments. Start the "
            f"interface, then follow the links on the run and campaign pages:</p><pre><code>mlflow "
            f"ui --backend-store-uri {esc(m['tracking_uri'])} --port 5000</code></pre>"
        )
    return Section("tracking", "Run tracking (MLflow)", body)


def build_run_page(run_dir: Path, out: Path | None = None, *, interactive: bool = True) -> Path:
    """The hub over one run folder, written to ``out`` (default ``<run>/report/hub``)."""
    out = out or (run_dir / "report" / "hub")
    home = build_hub(run_dir, out, interactive=interactive)
    runs = json.loads((out / DATA / "index.js").read_text()[len("window.XINDEX=") : -1])["runs"]
    page = next((r["page"] for r in runs if r.get("dir")), None)
    return out / page if page else home
