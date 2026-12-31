r"""Figure 1.3 — Loss decomposition stack.

Stacked-area chart of the individual loss terms over training, with the logged
total overlaid as a thin line; terms that go negative are drawn as lines instead. Demonstrates which term dominates and
justifies weighting choices.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.infrastructure.reporting.legend import (
    arm_palette,
    collect_handles,
    reserve_legend_space,
    shared_legend,
    sparse_ticks,
)
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.metric_names import parse_metric_name
from spectramr.infrastructure.reporting.palette import INK, REFERENCE
from spectramr.infrastructure.reporting.plotters._curve_panels import TRAIN_TOTALS
from spectramr.infrastructure.reporting.style import (
    pretty_label,
    save_figure,
    use_default_style,
)

#: Loss columns that are the sum, not a term of it; stacking one doubles the total.
_TOTALS = frozenset({*TRAIN_TOTALS, "d_total_loss"})
_MAX_TERMS = 8


def _is_term(metric: str) -> bool:
    """False for counters logged beside the losses and for the per-R copies of a term."""
    return "nonfinite" not in metric.lower() and parse_metric_name(metric).is_headline


def _fold_small(pivot: pd.DataFrame) -> pd.DataFrame:
    """Largest terms first; the tail beyond the palette becomes one ``other terms`` column."""
    order = pivot.abs().mean().sort_values(ascending=False).index
    pivot = pivot[order]
    if len(order) <= _MAX_TERMS:
        return pivot
    kept = pivot.iloc[:, : _MAX_TERMS - 1].copy()
    kept["other terms"] = pivot.iloc[:, _MAX_TERMS - 1 :].sum(axis=1)
    return kept


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    component_keyword: str = "loss",
    total_metric: str | None = "loss",
    method: str | None = None,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Build the stacked-area loss decomposition.

    Args:
        component_keyword: Substring used to identify component metrics
            (default: ``"loss"``). Metrics whose names contain it are
            stacked, except totals, counters and per-R copies.
        total_metric: Metric name to overlay as the total. Set to None
            to skip the overlay.
        method: Optionally restrict to a single method name.
    """
    out_path = Path(out_path)
    if df.empty:
        return None
    sub = df[df["split"] == "train"].copy() if "split" in df.columns else df.copy()
    if method is not None:
        sub = sub[sub["method"] == method]
    if sub.empty:
        return None
    metrics = [m for m in sub["metric"].unique() if component_keyword in m.lower()]
    if not metrics:
        return None
    component_metrics = [m for m in metrics if m not in _TOTALS | {total_metric} and _is_term(m)]
    if not component_metrics:
        return None

    use_default_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.2))

    # Build a per-step matrix of component values
    pivot = (
        sub[sub["metric"].isin(component_metrics)]
        .pivot_table(index="step", columns="metric", values="value", aggfunc="mean")
        .fillna(0)
        .sort_index()
    )
    if pivot.empty:
        plt.close(fig)
        return None
    pivot = _fold_small(pivot)
    colours = list(arm_palette(list(pivot.columns)).values())
    signed = bool((pivot < 0).any(axis=None))
    if pivot.shape[1] == 1:
        # one component is its own total: a line, not a stack with the same line over it
        ax.plot(pivot.index, pivot.iloc[:, 0].values, color=colours[0], linewidth=0.9,
                label=pretty_label(pivot.columns[0]))
        total_metric = None
    elif signed:
        # areas of opposite sign overlap instead of adding up
        for name, colour in zip(pivot.columns, colours, strict=True):
            ax.plot(pivot.index, pivot[name], color=colour, lw=1.0, label=pretty_label(name))
        ax.axhline(0, color=REFERENCE, lw=0.6)
    else:
        ax.stackplot(
            pivot.index,
            pivot.T.values,
            labels=[pretty_label(c) for c in pivot.columns],
            colors=colours,
            edgecolor="white",
            linewidth=0.3,
        )

    # Total overlay
    if total_metric is not None:
        total_df = sub[sub["metric"] == total_metric].groupby("step")["value"].mean()
        if not total_df.empty:
            ax.plot(
                total_df.index,
                total_df.values,
                color=INK,
                linewidth=0.9,
                label="logged total",
            )

    ax.set_xlabel(pretty_label("step"))
    ax.set_ylabel("loss terms" if signed else "loss terms, stacked")
    shared_legend(fig, *collect_handles([ax]))
    sparse_ticks(ax)
    fig.tight_layout(rect=(0, reserve_legend_space(fig), 1, 1))
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0], out_path)
    if metadata is not None:
        write_sidecar(primary, metadata)
    return primary
