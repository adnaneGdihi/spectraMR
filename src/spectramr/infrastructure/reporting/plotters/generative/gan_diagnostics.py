r"""GAN-specific diagnostics:
discriminator accuracy ≈ 0.5 at equilibrium, WGAN-GP gradient norm (target 1),
generator/discriminator loss ratio.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.core.metrics.diagnostic_columns import D_ACC_COLUMN, GP_NORM_COLUMN
from spectramr.infrastructure.reporting.legend import sparse_ticks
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
    keys = {
        D_ACC_COLUMN: "D acc",
        "g_loss": "G loss",
        "d_loss": "D loss",
        GP_NORM_COLUMN: "‖∇D‖",
    }
    avail = {short: lab for short, lab in keys.items() if short in set(df["metric"].unique())}
    if not avail:
        return None

    use_default_style()
    fig, axes = plt.subplots(1, 2, figsize=(column_width("onehalf"), 2.0))
    # Left: D acc
    ax_acc = axes[0]
    plotted_acc = False
    if D_ACC_COLUMN in avail:
        d = df[df["metric"] == D_ACC_COLUMN].groupby("step")["value"].mean()
        ax_acc.plot(d.index, d.values, color=SERIES)
        plotted_acc = True
    if plotted_acc:
        ax_acc.axhline(0.5, color=REFERENCE, linestyle="--", linewidth=0.6)
        ax_acc.set_xlabel("training step")
        ax_acc.set_ylabel("discriminator accuracy")
        ax_acc.set_title("Discriminator accuracy (line: equilibrium)")
    else:
        ax_acc.set_axis_off()

    # Right: G/D loss ratio
    ax_lr = axes[1]
    if "g_loss" in avail and "d_loss" in avail:
        g = df[df["metric"] == "g_loss"].groupby("step")["value"].mean()
        d = df[df["metric"] == "d_loss"].groupby("step")["value"].mean()
        common = g.index.intersection(d.index)
        ratio = (g.loc[common] / d.loc[common].replace(0, float("nan"))).dropna()
        ax_lr.plot(ratio.index, ratio.values, color=SECOND)
        ax_lr.axhline(1.0, color=REFERENCE, linestyle="--", linewidth=0.6)
        ax_lr.set_xlabel("training step")
        ax_lr.set_ylabel("G/D loss ratio")
        ax_lr.set_title("Generator to discriminator loss")
    elif GP_NORM_COLUMN in avail:
        g = df[df["metric"] == GP_NORM_COLUMN].groupby("step")["value"].mean()
        ax_lr.plot(g.index, g.values, color=SERIES)
        ax_lr.axhline(1.0, color=REFERENCE, linestyle="--", linewidth=0.6)
        ax_lr.set_xlabel("training step")
        ax_lr.set_ylabel("‖∇D‖")
        ax_lr.set_title("Gradient-penalty norm")
    else:
        ax_lr.set_axis_off()

    for i, ax in enumerate(a for a in axes if a.axison):
        panel_label(ax, panel_letter(i))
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
