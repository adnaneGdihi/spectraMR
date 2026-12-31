r"""Figure A.2 — Contrast-to-contrast synthesis.

Per-row layout (6 columns; 5 when the cases carry no input):

    input | synthesised | real target | residual + colorbar | residual histogram | joint histogram (with MI)

Annotations:
* Synthesised image: PSNR / SSIM / L1 versus real target.
* Residual map: symmetric RdBu_r with colorbar; L1 annotation.
* Residual histogram: L1 mean, signed bias, σ.
* Joint histogram: mutual information annotated.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure
from spectramr.infrastructure.reporting.palette import DENSITY, REFERENCE
from spectramr.infrastructure.reporting.plotters._comparison_helpers import (
    add_image_panel,
    add_residual_histogram,
    add_residual_panel,
    case_scores,
    write_scores,
)
from spectramr.infrastructure.reporting.style import save_plot, use_default_style


def _mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    h, _, _ = np.histogram2d(x.ravel(), y.ravel(), bins=bins)
    p = h / h.sum().clip(min=1)
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(nz, p / (px @ py).clip(min=1e-12), 1.0)
        return float((p[nz] * np.log(ratio[nz])).sum())


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    cases: Sequence[dict] | None = None,
    formats: tuple[str, ...] | None = None,
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Build the c2c synthesis figure.

    Args:
        cases: dicts with arrays ``pred``, ``target`` (real target) and, when
            recorded, ``input``; the input column is drawn only if every case has
            one. Optional ``name`` for the row label.
    """
    if cases is None or len(cases) == 0:
        return None
    out_path = Path(out_path)

    use_default_style()
    # Cases from saved PNG pairs carry no input, and the loader refuses to invent one.
    has_input = all("input" in case for case in cases)
    col_titles = (["input"] if has_input else []) + [
        "synthesised",
        "real",
        "synth \u2212 real",
        "residuals",
        "joint density",
    ]
    off = len(col_titles) - 5
    n_rows = len(cases)
    n_cols = len(col_titles)
    col_w, row_h = 1.65, 1.6
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * col_w * 0.8, n_rows * row_h * 0.85),
        squeeze=False,
        layout="constrained",
    )

    scores = []
    for r, case in enumerate(cases):
        pred = np.asarray(case["pred"]).squeeze().astype(float)
        target = np.asarray(case["target"]).squeeze().astype(float)
        row_label = case.get("name")
        mi = _mutual_information(target, pred)
        scores.append({"case": row_label or r, **case_scores(pred, target), "mutual_info": mi})

        if has_input:
            add_image_panel(
                axes[r][0],
                np.asarray(case["input"]).squeeze().astype(float),
                title=col_titles[0] if r == 0 else None,
                row_label=row_label,
            )
        add_image_panel(
            axes[r][off],
            pred,
            title=col_titles[off] if r == 0 else None,
            row_label=None if has_input else row_label,
        )
        add_image_panel(
            axes[r][off + 1],
            target,
            title=col_titles[off + 1] if r == 0 else None,
        )
        abs_max, residual = add_residual_panel(
            axes[r][off + 2],
            pred,
            target,
            title=col_titles[off + 2] if r == 0 else None,
            fig=fig,
        )
        add_residual_histogram(
            axes[r][off + 3],
            residual,
            abs_max=abs_max,
            title=col_titles[off + 3] if r == 0 else None,
        )
        # Joint histogram of (target, pred) intensities (their mutual information goes to the scores file)
        ax = axes[r][off + 4]
        h, _, _ = np.histogram2d(
            target.ravel(),
            pred.ravel(),
            bins=64,
            range=[[0, 1], [0, 1]],
        )
        ax.imshow(
            np.ma.masked_equal(np.log1p(h.T), 0),
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap=DENSITY,
            aspect="equal",
            interpolation="nearest",
        )
        ax.plot([0, 1], [0, 1], "--", color=REFERENCE, linewidth=0.7)
        ax.set_xlabel("real")
        ax.set_ylabel("synthesised")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        if r == 0:
            ax.set_title(col_titles[off + 4])

    write_scores(out_path, scores)
    if metadata is not None:
        stamp_figure(fig, metadata)
    return save_plot(fig, out_path, formats=formats, dpi=dpi, metadata=metadata)
