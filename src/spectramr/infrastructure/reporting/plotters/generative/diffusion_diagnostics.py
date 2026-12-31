r"""Diffusion / score-based diagnostics: noise-pred loss vs. timestep,
sample-quality vs. NFE, CFG-scale sweep.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.core.metrics.diagnostic_columns import TIMESTEP_SQERR_PREFIX, column_index
from spectramr.infrastructure.reporting.legend import sparse_ticks
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import SERIES
from spectramr.infrastructure.reporting.style import save_figure, use_default_style


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    if df.empty:
        return None
    out_path = Path(out_path)

    per_t = _error_by_timestep(df)
    quality_vs_nfe = "psnr_vs_nfe"
    cfg_sweep = "psnr_vs_cfg"

    rows: list[tuple[str, str, str]] = []
    if not per_t.empty:
        rows.append((TIMESTEP_SQERR_PREFIX, "per-sample MSE", "timestep t (bin start)"))
    for m, ylabel, xlabel in (
        (quality_vs_nfe, "PSNR (dB)", "sampling steps (NFE)"),
        (cfg_sweep, "PSNR (dB)", "guidance scale"),
    ):
        if m in set(df["metric"].unique()):
            rows.append((m, ylabel, xlabel))
    if not rows:
        return None

    use_default_style()
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.0), squeeze=False)
    for i, (m, ylab, xlab) in enumerate(rows):
        ax = axes[0][i]
        if m == TIMESTEP_SQERR_PREFIX:
            ax.plot(per_t.index, per_t.values, color=SERIES, marker="o", markersize=2)
            ax.set_yscale("log")
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            ax.set_title("Error by timestep, last quarter of training")
            sparse_ticks(ax)
            continue
        sub = df[df["metric"] == m]
        # Use 'step' column as the abscissa (binned timestep / NFE / scale)
        med = sub.groupby("step")["value"].median()
        if not med.empty:
            ax.plot(med.index, med.values, color=SERIES)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(f"Quality by {xlab}")
        sparse_ticks(ax)
    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0], out_path)
    if metadata is not None:
        write_sidecar(primary, metadata)
    return primary


def _error_by_timestep(df: pd.DataFrame) -> pd.Series:
    """Median per-bin error over the last quarter of logged steps, indexed by bin start."""
    starts = {m: column_index(m, TIMESTEP_SQERR_PREFIX) for m in df["metric"].unique()}
    starts = {m: t for m, t in starts.items() if t is not None}
    sub = df[df["metric"].isin(starts)].dropna(subset=["value"])
    if sub.empty:
        return pd.Series(dtype=float)
    sub = sub[sub["step"] >= sub["step"].quantile(0.75)]
    per_bin = sub.groupby("metric")["value"].median()
    per_bin.index = [starts[m] for m in per_bin.index]
    return per_bin.sort_index()
