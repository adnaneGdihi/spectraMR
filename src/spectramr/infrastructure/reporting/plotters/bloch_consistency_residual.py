"""Figure B3 — Bloch-equivariance residual per tissue compartment (Idea 3).

Visualises the per-tissue Bloch-equivariance residual

    ‖ B_θ ( F^B_ULF(q) ) − F^B_HF(q) ‖

stratified by tissue class (white matter, grey matter, CSF, fat,
muscle) so the reader can see where the translator is faithful to the
forward model and where it drifts. Input is a dataframe with one row
per (tissue_class, training_step) pair containing the residual
magnitude.
"""

from __future__ import annotations

import logging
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
from spectramr.infrastructure.reporting.metadata import (
    RunMetadata,
    stamp_figure,
)
from spectramr.infrastructure.reporting.palette import INK, MUTED
from spectramr.infrastructure.reporting.style import (
    column_width,
    panel_label,
    panel_letter,
    save_plot,
    use_default_style,
)

logger = logging.getLogger(__name__)


_TISSUE_ORDER = ["WM", "GM", "CSF", "fat", "muscle"]


def make(
    df: pd.DataFrame | None,
    out_path: str | Path,
    *,
    tissue_column: str = "tissue",
    residual_column: str = "bloch_eq_residual",
    step_column: str = "step",
    formats: tuple[str, ...] | None = None,
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Render Bloch-equivariance residual stratified by tissue class.

    Args:
        df: Long-form dataframe with one row per (tissue, step) and a
            scalar residual. The plotter is permissive — missing tissues
            simply do not appear.
        out_path: Destination PDF.
        tissue_column / residual_column / step_column: Column names so
            callers can plug in alternate schemas without renaming.
        metadata: Provenance stamp.

    Returns:
        Output path on success, ``None`` on missing data.
    """
    out_path = Path(out_path)
    if df is None or df.empty:
        logger.info("fig_b3: empty dataframe — skipping")
        return None
    required = {tissue_column, residual_column, step_column}
    if not required <= set(df.columns):
        logger.warning(
            "fig_b3: missing required columns %s; got %s",
            required - set(df.columns),
            list(df.columns),
        )
        return None

    use_default_style()
    fig, (ax_line, ax_box) = plt.subplots(1, 2, figsize=(column_width("double"), 2.4))

    # Left panel: residual vs. step, one line per tissue.
    sub = df[[tissue_column, residual_column, step_column]].dropna()
    tissues_present = [t for t in _TISSUE_ORDER if t in sub[tissue_column].unique()]
    tissues_present += sorted(set(sub[tissue_column].unique()) - set(tissues_present))
    palette = arm_palette([str(t) for t in tissues_present])
    for tissue in tissues_present:
        # several scans share a step: their median, with the interquartile band
        by_step = sub[sub[tissue_column] == tissue].groupby(step_column)[residual_column]
        q = by_step.quantile([0.25, 0.5, 0.75]).unstack()
        colour = palette[str(tissue)]
        ax_line.plot(q.index, q[0.5], label=str(tissue), color=colour, linewidth=1.2)
        if by_step.size().max() > 1:
            ax_line.fill_between(q.index, q[0.25], q[0.75], color=colour, alpha=0.15, lw=0)
    ax_line.set_xlabel("training step")
    ax_line.set_ylabel("Bloch residual")
    ax_line.set_title("Residual during training")
    ax_line.set_yscale("log")
    shared_legend(fig, *collect_handles([ax_line]))

    # Right panel: final-epoch boxplot by tissue.
    final_step = sub[step_column].max()
    final = sub[sub[step_column] == final_step]
    if not final.empty:
        data_box = [
            final[final[tissue_column] == t][residual_column].to_numpy() for t in tissues_present
        ]
        # Matplotlib 3.9+ renamed ``labels`` to ``tick_labels``; we set
        # tick labels manually for forward compatibility with both.
        boxes = ax_box.boxplot(
            data_box,
            widths=0.5,
            patch_artist=True,
            medianprops={"color": INK, "lw": 1.2},
            flierprops={"marker": ".", "ms": 3, "mec": MUTED},
        )
        for box, tissue in zip(boxes["boxes"], tissues_present, strict=True):
            box.set(facecolor=palette[str(tissue)], alpha=0.45, edgecolor=INK, linewidth=0.5)
        ax_box.set_xticks(range(1, len(tissues_present) + 1))
        ax_box.set_xticklabels(tissues_present)
        ax_box.set_yscale("log")
        ax_box.set_ylabel("Bloch residual")
        ax_box.set_title(f"Spread across scans at step {int(final_step)}")
    else:
        ax_box.set_axis_off()

    if metadata is not None:
        stamp_figure(fig, metadata)
    for i, ax in enumerate((ax_line, ax_box)):
        panel_label(ax, panel_letter(i))
        sparse_ticks(ax)
    fig.tight_layout(rect=(0, reserve_legend_space(fig), 1, 1))
    return save_plot(fig, out_path, formats=formats, dpi=dpi, metadata=metadata)


__all__ = ["make"]
