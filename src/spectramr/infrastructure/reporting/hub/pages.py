"""The hub's page kinds and the one writer they share.

Every page loads the same index (``_hub_data/index.js``) and scripts; ``window.XPAGE`` says
which page it is (home, campaign, run, reports) and how far it sits from the hub root, so
the scripts render only the sections the page holds and prefix every relative link.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from spectramr.infrastructure.reporting.dashboard.shell import Section, render_page

ASSETS = "_assets"
DATA = "_hub_data"  # deleted and rewritten on every build, so never a name a run uses
SCRIPTS = (
    "hub_core.js",
    "hub_table.js",
    "hub_views.js",
    "hub_strip.js",
    "hub_result.js",
    "hub_campaign.js",
    "hub_run.js",
    "hub_detail.js",
)

# Section id -> (title, container html, note). Ids are the contract with the hub_*.js files.
BLOCKS: dict[str, tuple[str, str, str | None]] = {
    "overview": (
        "Campaigns at a glance",
        "<dl id='x-tiles' class='x-tiles'></dl><div id='x-strip' class='x-strip'></div>",
        None,
    ),
    "compute": ("GPU hours", "<div id='x-status'></div>", None),
    "purpose": (
        "What this campaign tests",
        "<div id='x-cp-purpose'></div>",
        None,
    ),
    "result": (
        "Result against the baseline",
        "<div class='x-ctl' id='x-rs-ctl'></div><p id='x-rs-verdict' class='x-verdict'></p>"
        "<div id='x-rs-chart'></div><div id='x-rs-note' class='meta'></div>"
        "<h3>Every metric at once</h3><div class='x-ctl' id='x-rs-card-ctl'></div>"
        "<div id='x-rs-card' class='tbl-wrap'></div>",
        None,
    ),
    "design": (
        "What differs between the arms",
        "<div id='x-cp-design' class='tbl-wrap'></div>",
        "Read from each run's resolved config. The baseline row shows its values; every other "
        "row shows only what the arm changes. Hover a heading for the full config key.",
    ),
    "leaderboard": (
        "Test leaderboard",
        "<div class='x-ctl' id='x-lb-ctl'></div><div id='x-lb-chart'></div>"
        "<button type='button' class='x-more' id='x-lb-more' hidden></button>"
        "<div id='x-lb-table' class='tbl-wrap'></div>",
        "One row per run and inference folder, drawn from its zero-filled input to its "
        "reconstruction. Click a heading to sort; tick a row to plot its curves.",
    ),
    "bands": (
        "Band metrics",
        "<div class='x-ctl' id='x-band-ctl'></div><div id='x-band-chart'></div>",
        "The same quantity in the low, mid and high thirds of k-space, one row per run.",
    ),
    "sweep": (
        "Acceleration sweep",
        "<div class='x-ctl' id='x-sw-ctl'></div><div id='x-sw-chart'></div>",
        "R and pattern are read from each run's declared masking transform, not its name.",
    ),
    "scatter": (
        "Metric vs metric",
        "<div class='x-ctl' id='x-sc-ctl'></div><div id='x-sc-chart'></div>",
        "Named runs are not beaten on both metrics at once by any other run shown.",
    ),
    "curves": (
        "Training curves",
        "<div class='x-ctl' id='x-cv-ctl'></div><div class='x-two'><div id='x-cv-train'></div>"
        "<div id='x-cv-val'></div></div>",
        "Add a run to overlay it; on a campaign page, tick it in a table or click it in the strip.",
    ),
    "slices": (
        "Per-slice explorer",
        "<div class='x-ctl' id='x-sl-ctl'></div><div id='x-sl-chart'></div>"
        "<div id='x-sl-img' class='x-sl-img'></div>",
        "Per-slice test metrics for one test row; click a point to open its slice PNG.",
    ),
    "figwall": (
        "One figure, every arm",
        "<div class='x-ctl' id='x-cp-figs-ctl'></div><div id='x-cp-figs' class='gallery'></div>",
        "Pick a figure the end-of-run report drew; it is shown for every run that has it.",
    ),
    "runs": (
        "Runs",
        "<div class='x-ctl' id='x-rn-ctl'></div><div id='x-rn-table' class='tbl-wrap'></div>",
        "Status comes from each run's run_summary.json; the campaign state is often stale.",
    ),
    "run-facts": (
        "Summary",
        "<dl id='x-run-tiles' class='x-tiles'></dl><div id='x-run-facts'></div>",
        None,
    ),
    "run-result": (
        "Against the baseline",
        "<div class='x-ctl' id='x-rr-ctl'></div><div id='x-rr-table' class='tbl-wrap'></div>"
        "<div id='x-rr-note' class='meta'></div>",
        None,
    ),
    "run-tests": (
        "Test results",
        "<div id='x-run-tests' class='tbl-wrap'></div>",
        "One row per inference folder of this run.",
    ),
    "run-diag": (
        "Diagnostics",
        "<div id='x-run-diag'></div>",
        "The physics and statistics metrics this run computed, grouped by what they measure.",
    ),
    "run-grads": (
        "Gradients",
        "<div class='x-ctl' id='x-run-grads-ctl'></div><div id='x-run-grads'></div>",
        "Each layer's update-to-weight ratio (the step the optimizer applied, relative to the "
        "weights) or its share of the total gradient norm, on the histogram cadence.",
    ),
    "run-conflict": (
        "Loss-term gradient conflict",
        "<div id='x-run-conflict'></div>",
        "Cosine between the gradients of the weighted loss terms (negative: the terms pull "
        "the weights in opposing directions), at the latest sampled step and over training.",
    ),
    "run-saliency": (
        "k-space line saliency",
        "<div id='x-run-saliency'></div>",
        "Error change when one phase-encode line is dropped (acquired) or added from the fully "
        "sampled k-space (unacquired), per probed test slice; positive: the line helps.",
    ),
    "run-embed": (
        "Bottleneck embeddings",
        "<div class='x-ctl' id='x-run-embed-ctl'></div><div id='x-run-embed'></div>",
        "Each validated sample's pooled bottleneck features, projected on the pass's own two "
        "principal axes and coloured by contrast (by subject where no contrast is named).",
    ),
    "run-val": ("Validation images", "<div id='x-run-val'></div>", None),
    "run-snap": ("Debug snapshots", "<div id='x-run-snap'></div>", None),
    "run-figs": ("Figures", "<div id='x-run-figs'></div>", None),
}

HOME = (
    "overview",
    "leaderboard",
    "bands",
    "sweep",
    "scatter",
    "curves",
    "slices",
    "compute",
    "runs",
)
CAMPAIGN = (
    "purpose",
    "overview",
    "result",
    "design",
    "leaderboard",
    "bands",
    "sweep",
    "scatter",
    "curves",
    "slices",
    "figwall",
    "runs",
)
RUN = (
    "run-facts",
    "run-result",
    "run-tests",
    "run-diag",
    "run-grads",
    "run-conflict",
    "run-saliency",
    "run-embed",
    "curves",
    "slices",
    "run-val",
    "run-snap",
    "run-figs",
)


def _json(payload: object) -> str:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def write_page(
    out: Path,
    path: str,
    *,
    title: str,
    blocks: Sequence[str],
    xpage: Mapping[str, object],
    crumbs: Sequence[tuple[str, str | None]] = (),
    lede: str | None = None,
    provenance: Mapping[str, object] | None = None,
    extra: Sequence[Section] = (),
    filters: bool = True,
    titles: Mapping[str, str] | None = None,
) -> Path:
    """Write one hub page at ``out / path``; ``blocks`` are ``BLOCKS`` ids in display order."""
    root = "../" * path.count("/")
    page = dict(xpage, root=root)
    head = (
        f"<link rel='stylesheet' href='{root}{ASSETS}/hub.css'>"
        f"<script src='{root}{ASSETS}/plotly.min.js'></script>"
        f"<script src='{root}{DATA}/index.js'></script>"
        f"<script>window.XPAGE={_json(page)};window.XDATA='{root}{DATA}';</script>"
        + ("<div class='x-bar' id='x-filters'></div>" if filters else "")
        + "<pre id='x-err' class='x-err' hidden></pre>"
    )
    tail = "".join(f"<script src='{root}{ASSETS}/{n}'></script>" for n in SCRIPTS)
    titles = titles or {}
    sections = [
        Section(b, titles.get(b, BLOCKS[b][0]), BLOCKS[b][1], note=BLOCKS[b][2]) for b in blocks
    ]
    sections += list(extra)
    # The filter bar opens the run sections, after a campaign's own description.
    at = list(blocks).index("overview") if "overview" in blocks else 0
    s = sections[at]
    sections[at] = Section(s.id, s.title, head + s.body, note=s.note)
    last = sections[-1]
    sections[-1] = Section(last.id, last.title, last.body + tail, note=last.note)
    return render_page(
        out / path,
        title=title,
        lede=lede,
        sections=sections,
        crumbs=crumbs,
        provenance=provenance,
        assets=out / ASSETS,
    )
