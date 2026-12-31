r"""Figure 1.11 — Stratified ("error by regime") performance bars."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.legend import (
    arm_palette,
    collect_handles,
    reserve_legend_space,
    shared_legend,
    sparse_ticks,
)
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import RULE
from spectramr.infrastructure.reporting.plotters._stats import t_ci_half_width
from spectramr.infrastructure.reporting.style import (
    column_width,
    pretty_label,
    save_figure,
    use_default_style,
)


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    stratified_df: pd.DataFrame | None = None,
    metric: str = "psnr",
    group_col: str = "subgroup",
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Mean per subgroup with its 95 % CI, one marker per method.

    Args:
        stratified_df: Long table with at minimum
            ``[method, group_col, metric, value]``. Aggregator can build
            this from a per-subject final-eval JSON joined with cohort
            metadata.
    """
    if stratified_df is None or stratified_df.empty:
        return None
    sub = stratified_df[stratified_df.get("metric", metric) == metric].copy()
    if sub.empty or group_col not in sub.columns:
        return None

    out_path = Path(out_path)
    use_default_style()

    methods = list(sub["method"].unique()) if "method" in sub.columns else ["overall"]
    groups = list(sub[group_col].unique())

    width = min(column_width("double"), max(column_width("single"), 0.5 * len(groups) + 1.2))
    fig, ax = plt.subplots(figsize=(width, 2.3))
    step = 0.7 / max(len(methods), 1)
    palette = arm_palette([str(m) for m in methods])
    x = np.arange(len(groups))

    for i, m in enumerate(methods):
        slot = sub[sub["method"] == m] if "method" in sub.columns else sub
        means: list[float] = []
        ci_half: list[float] = []
        for g in groups:
            v = slot[slot[group_col] == g]["value"].dropna().to_numpy().astype(float)
            if v.size == 0:
                means.append(np.nan)
                ci_half.append(0)
            else:
                means.append(float(v.mean()))
                # Student-t CI half-width — z=1.96 is too narrow for small n
                # (see _stats.t_ci_half_width).
                ci_half.append(t_ci_half_width(v))
        # markers, not bars: these scores have no meaningful zero to grow a bar from
        ax.errorbar(
            x + (i - (len(methods) - 1) / 2) * step,
            means,
            yerr=ci_half,
            fmt="o",
            ms=4,
            capsize=2,
            elinewidth=0.9,
            color=palette[str(m)],
            label=str(m),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    for edge in x[:-1] + 0.5:
        ax.axvline(edge, color=RULE, lw=0.5, zorder=0)
    ax.set_ylabel(pretty_label(metric))
    ax.set_xlabel(pretty_label(group_col))
    sparse_ticks(ax, axes="y")
    if len(methods) > 1:
        shared_legend(fig, *collect_handles([ax]))

    fig.tight_layout(rect=(0, reserve_legend_space(fig), 1, 1))
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0], out_path)
    if metadata is not None:
        write_sidecar(primary, metadata)
    return primary
