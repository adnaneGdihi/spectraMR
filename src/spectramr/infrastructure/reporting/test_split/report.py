"""The held-out test pass's summary tables and distribution figure.

Summary tables (overall, per contrast, per acquisition situation) and one distribution panel
per metric, read from the files the test pass wrote. The run's hub page shows them together
with every rendered slice; this module writes no HTML.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.style import save_plot
from spectramr.infrastructure.reporting.test_split.summary import (
    situation_columns,
    write_summary,
)

DISTRIBUTIONS_PNG = "distributions.png"
def _group_label(row: pd.Series, keys: list[str]) -> str:
    parts = []
    for key in keys:
        value = row[key]
        if isinstance(value, float) and math.isnan(value):
            continue
        parts.append(f"R={value:g}" if "acceleration" in key else str(value))
    return " · ".join(parts) or "all"


def plot_distributions(long: pd.DataFrame, out_path: Path) -> Path | None:
    """Box + jittered strip per metric, one box per contrast x situation group."""
    long = long[np.isfinite(long["value"])]
    if long.empty:
        return None
    keys = [k for k in ("contrast", *situation_columns(long)) if k in long.columns]
    long = long.assign(group=long.apply(_group_label, axis=1, keys=keys))
    metrics = sorted(long["metric"].unique())
    ncols = min(3, len(metrics))
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, metric in zip(axes.flat, metrics, strict=False):
        part = long[long["metric"] == metric]
        groups = sorted(part["group"].unique())
        data = [part.loc[part["group"] == g, "value"].to_numpy() for g in groups]
        ax.boxplot(data, showfliers=False, widths=0.5)
        for i, values in enumerate(data, start=1):
            ax.scatter(i + rng.uniform(-0.18, 0.18, values.size), values, s=4, alpha=0.35)
        ax.set_xticks(range(1, len(groups) + 1), groups, rotation=30, ha="right", fontsize=8)
        ax.set_title(metric, fontsize=10)
    for ax in list(axes.flat)[len(metrics) :]:
        ax.set_visible(False)
    fig.tight_layout()
    saved = save_plot(fig, out_path, dpi=110)
    plt.close(fig)
    return saved


def write_test_outputs(test_dir: Path) -> Path | None:
    """Write the summary tables and the distribution figure under ``test_dir``.

    Returns the figure, or None when the test pass scored nothing finite.
    """
    test_dir = Path(test_dir)
    table, long, _summary = write_summary(test_dir)
    if table.empty:
        return None
    return plot_distributions(long, test_dir / DISTRIBUTIONS_PNG)


__all__ = ["DISTRIBUTIONS_PNG", "plot_distributions", "write_test_outputs"]
