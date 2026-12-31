r"""Figure 1.16 — Run summary card.

A one-glance triage card: run provenance facts (``split="run"`` rows from
``run_summary.json``) and the final scalars, side by side with the headline
validation metrics *at the selected checkpoint* (:mod:`..views`). The
``final_metrics.json`` ``best`` block is only the fallback for a run with no
validation log: it holds each metric's own optimum, taken at different
checkpoints, so it describes no single model.
Several arms share the card as value columns, each at its own checkpoint.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.metric_names import (
    annotate_frame,
    parse_metric_name,
    quality_metrics,
)
from spectramr.infrastructure.reporting.palette import MUTED, RULE
from spectramr.infrastructure.reporting.style import (
    column_width,
    pretty_label,
    save_figure,
    use_default_style,
)
from spectramr.infrastructure.reporting.views import snapshot

logger = logging.getLogger(__name__)

# Facts in display order with their formats; the label already names the unit.
_FACT_FORMATS = {
    "params_m": "{:.2f}",
    "iterations_per_sec": "{:.2f}",
    "duration_min": "{:.1f}",
    "effective_batch": "{:.0f}",
    "final_loss": "{:.4g}",
    "early_stopping_best_iteration": "{:.0f}",
}

#: A card is a glance, not the run summary table: rows and arms beyond these are left out.
MAX_METRIC_ROWS = 10
MAX_ARMS = 4
_ROW_INCHES = 0.17

Rows = list[tuple[str, list[str]]]


def _table(frame: pd.DataFrame, names: list[str], arms: list[str]) -> Rows:
    """``(label, value per arm)`` for each metric of ``names``; an arm without it shows a dash."""
    last = frame.dropna(subset=["value"]).groupby(["metric", "method"])["value"].last()
    return [
        (
            pretty_label(parse_metric_name(name).base),
            [
                _FACT_FORMATS.get(name, "{:.4g}").format(last[name, arm])
                if (name, arm) in last.index
                else "\u2013"
                for arm in arms
            ],
        )
        for name in names
    ]


def _fact_rows(df: pd.DataFrame, arms: list[str]) -> Rows:
    facts = df[df["split"].isin(["run", "final"])]
    present = set(facts["metric"])
    return _table(facts, [f for f in _FACT_FORMATS if f in present], arms)


def _metric_columns(frame: pd.DataFrame) -> list[str]:
    """Leading quality metrics, each followed by its zero-filled score when logged."""
    head = frame[frame["headline"].astype(bool)]
    by_base = dict(zip(head["base_metric"], head["metric"], strict=True))
    picked: list[str] = []
    for base in quality_metrics(by_base, MAX_METRIC_ROWS):
        picked += [by_base[b] for b in (base, f"zf_{base}") if b in by_base]
    return picked[:MAX_METRIC_ROWS]


def _checkpoint_rows(df: pd.DataFrame, view: str, arms: list[str]) -> tuple[str, Rows]:
    """Quality metrics of each arm at its own ``view`` pass, and that pass's step."""
    if "base_metric" not in df.columns:
        df = annotate_frame(df)
    snap = snapshot(df, view)
    if snap.empty or not (names := _metric_columns(snap)):
        best = df[df["split"] == "best"]
        return "Best value of each metric (any step)", _table(best, _metric_columns(best), arms)
    steps = snap.groupby("method")["step"].last()
    row = ("step", [f"{int(steps[a])}" if a in steps.index else "\u2013" for a in arms])
    return f"Validation, {view} checkpoint", [row, *_table(snap, names, arms)]


def _draw_table(ax, title: str, rows: Rows, arms: list[str], span: int) -> None:
    """Label left, one right-aligned value column per arm, a hairline under each row."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_title(title, fontweight="bold")
    head = 1 if len(arms) > 1 else 0
    ax.set_ylim(span, 0)
    left = 0.42 if head else 0.7
    edges = [left + (1 - left) * (i + 1) / len(arms) for i in range(len(arms))]
    small = plt.rcParams["xtick.labelsize"]
    if head:
        for x, arm in zip(edges, arms, strict=True):
            ax.text(x, 0.5, arm.replace("_", " "), ha="right", va="center", fontsize=small,
                    color=MUTED)
    for i, (label, values) in enumerate(rows, start=head):
        ax.text(0, i + 0.5, label, va="center", fontsize=small)
        for x, value in zip(edges, values, strict=True):
            ax.text(x, i + 0.5, value, ha="right", va="center", fontsize=small)
        ax.axhline(i + 1, color=RULE, lw=0.5)


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    view: str = "selected",
    **_ignored,
) -> Path | None:
    """Render the run-summary card. Returns ``None`` when no summary rows exist."""
    out_path = Path(out_path)
    if df.empty or "metric" not in df.columns or "split" not in df.columns:
        return None
    methods = [str(m) for m in pd.unique(df["method"])] if "method" in df.columns else ["run"]
    df = df.assign(method=df["method"].astype(str) if "method" in df.columns else "run")
    arms = methods[:MAX_ARMS]
    if len(methods) > MAX_ARMS:
        logger.info("run_summary_card: showing %d of %d arms", MAX_ARMS, len(methods))
    metric_title, metric_rows = _checkpoint_rows(df, view, arms)
    tables = [
        (title, rows)
        for title, rows in (("Run", _fact_rows(df, arms)), (metric_title, metric_rows))
        if rows
    ]
    if not tables:
        return None

    use_default_style()
    # several arms need the full width for their value columns, so the tables stack
    stacked = len(arms) > 1
    heads = 1 if stacked else 0
    counts = [len(rows) + heads for _, rows in tables]
    scale = plt.rcParams["font.size"] / 7.0
    n_rows = sum(counts) + 1.6 * len(counts) if stacked else max(counts) + 1.6
    fig, axes = plt.subplots(
        len(tables) if stacked else 1,
        1 if stacked else len(tables),
        figsize=(column_width("double" if stacked else "onehalf"), n_rows * _ROW_INCHES * scale + 0.3),
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": counts} if stacked else {"wspace": 0.12},
    )
    for ax, (title, rows), count in zip(axes.ravel(), tables, counts, strict=True):
        _draw_table(ax, title, rows, arms, count if stacked else max(counts))
    if not stacked:
        fig.suptitle(arms[0], x=0.01, ha="left")
    if metadata is not None:
        stamp_figure(fig, metadata)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0])
    if metadata is not None and primary is not None:
        write_sidecar(primary, metadata)
    return primary
