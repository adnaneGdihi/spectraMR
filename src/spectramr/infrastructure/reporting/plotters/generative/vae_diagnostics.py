r"""VAE diagnostics: reconstruction term vs. KL term over training,
posterior collapse check (per-latent KL distribution).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from spectramr.core.metrics.diagnostic_columns import KL_LATENT_PREFIX, column_index
from spectramr.infrastructure.reporting.legend import collect_handles, sparse_ticks
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import REFERENCE, SECOND, SERIES
from spectramr.infrastructure.reporting.style import (
    column_width,
    panel_label,
    panel_letter,
    save_figure,
    use_default_style,
)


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
    names = set(df["metric"].unique())
    # UnifiedVAELossComputer stamps the term as ``reconstruction``.
    rec_metric = next((m for m in ("reconstruction_loss", "reconstruction") if m in names), None)
    has_rec = rec_metric is not None
    has_kl = "kl_loss" in names or "kl" in names
    latent_cols = sorted(
        (m for m in names if column_index(m, KL_LATENT_PREFIX) is not None),
        key=lambda m: column_index(m, KL_LATENT_PREFIX),
    )
    has_per_latent = bool(latent_cols)
    if not (has_rec or has_kl or has_per_latent):
        return None

    use_default_style()
    fig, axes = plt.subplots(1, 2, figsize=(column_width("onehalf"), 2.0))

    # Left: rec vs KL over training
    ax_l = axes[0]
    plotted = False
    if has_rec:
        rec = df[df["metric"] == rec_metric].groupby("step")["value"].mean()
        ax_l.plot(rec.index, rec.values, color=SERIES, label="reconstruction")
        plotted = True
    if has_kl:
        kl_metric = "kl_loss" if "kl_loss" in names else "kl"
        kl = df[df["metric"] == kl_metric].groupby("step")["value"].mean()
        ax_l.plot(kl.index, kl.values, color=SECOND, label="KL")
        plotted = True
    if plotted:
        ax_l.set_xlabel("training step")
        ax_l.set_ylabel("loss")
        ax_l.set_yscale("log")
        handles, labels = collect_handles([ax_l])
        if len(labels) > 1:
            ax_l.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.1)
    else:
        ax_l.set_axis_off()

    # Right: per-latent KL distribution (collapse check)
    ax_r = axes[1]
    if has_per_latent:
        # Last logged window per slot; slot k is the k-th largest latent KL.
        sub = df[df["metric"].isin(latent_cols)].dropna(subset=["value"])
        last = sub.sort_values("step").groupby("metric")["value"].last()
        last = last.reindex([c for c in latent_cols if c in last.index])
        ax_r.bar(range(len(last)), last.values, color=SERIES)
        ax_r.axhline(
            0.05,
            color=REFERENCE,
            linestyle="--",
            linewidth=0.6,
        )
        ax_r.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_r.set_xlabel("latent (ranked by KL)")
        ax_r.set_ylabel("KL (nats)")
        ax_r.set_title("Per-latent KL (line: collapse, 0.05 nats)")
    else:
        ax_r.set_axis_off()

    for i, ax in enumerate(a for a in axes if a.axison):
        panel_label(ax, panel_letter(i))
        sparse_ticks(ax, axes="y" if ax is ax_r else "xy")
    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0], out_path)
    if metadata is not None:
        write_sidecar(primary, metadata)
    return primary
