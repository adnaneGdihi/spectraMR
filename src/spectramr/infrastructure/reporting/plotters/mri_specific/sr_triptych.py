r"""Figure A.1 — Super-resolution triptych grid.

Per-row layout (5 columns by default, plus an optional 6th radial-spectrum panel):

    LR (bicubic-up)  |  predicted  |  HR  |  residual + colorbar  |  residual histogram  [|  radial spectrum]

Per-image annotations: PSNR / SSIM / L1 (white-on-black, top-left),
making magnitude differences immediately readable.
Residual column uses a *symmetric* RdBu_r colormap with the absolute
range printed via the colorbar; the histogram column shares the same
x-range, plus shows L1 mean, signed bias, and residual σ.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.legend import sparse_ticks
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure
from spectramr.infrastructure.reporting.palette import INK, REFERENCE, SERIES
from spectramr.infrastructure.reporting.plotters._comparison_helpers import (
    add_image_panel,
    add_residual_histogram,
    add_residual_panel,
    case_scores,
    write_scores,
)
from spectramr.infrastructure.reporting.style import save_plot, use_default_style


def _radial_power_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.fft.fftshift(np.fft.fft2(image))
    p = np.abs(f) ** 2
    h, w = p.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(p.shape)
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(int)
    radial = np.bincount(r.ravel(), p.ravel()) / np.bincount(r.ravel()).clip(min=1)
    return np.arange(len(radial)), radial


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    cases: Sequence[dict] | None = None,
    show_spectrum: bool = True,
    formats: tuple[str, ...] | None = None,
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Build the SR triptych with residual + histogram + (optional) spectrum.

    Args:
        cases: list of dicts with arrays ``lr``, ``pred``, ``hr`` (all
            same H×W). Length ≥ 3 recommended.
        show_spectrum: Append a 6th column with the radial power spectrum.
    """
    if cases is None or len(cases) == 0:
        return None
    out_path = Path(out_path)

    use_default_style()
    n_rows = len(cases)
    n_cols = 5 + (1 if show_spectrum else 0)
    col_w = 1.7  # inches per column — give colorbar room
    row_h = 1.6
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * col_w * 0.8, n_rows * row_h * 0.85),
        squeeze=False,
        layout="constrained",
    )
    col_titles = [
        "LR (bicubic)",
        "predicted",
        "HR target",
        "pred \u2212 HR",
        "residuals",
    ]
    if show_spectrum:
        col_titles.append("spectrum")

    scores = []
    for r, case in enumerate(cases):
        lr = np.asarray(case["lr"]).squeeze().astype(float)
        pred = np.asarray(case["pred"]).squeeze().astype(float)
        hr = np.asarray(case["hr"]).squeeze().astype(float)
        row_label = case.get("name")
        scores.append({"case": row_label or r, **case_scores(pred, hr)})

        # 1. LR (no metric — it's the input, not a prediction)
        add_image_panel(
            axes[r][0],
            lr,
            title=col_titles[0] if r == 0 else None,
            row_label=row_label,
        )
        # 2. Predicted
        add_image_panel(
            axes[r][1],
            pred,
            title=col_titles[1] if r == 0 else None,
        )
        # 3. HR ground truth
        add_image_panel(
            axes[r][2],
            hr,
            title=col_titles[2] if r == 0 else None,
        )
        # 4. Residual map with colorbar
        abs_max, residual = add_residual_panel(
            axes[r][3],
            pred,
            hr,
            title=col_titles[3] if r == 0 else None,
            fig=fig,
        )
        # 5. Residual histogram with shared x-range
        add_residual_histogram(
            axes[r][4],
            residual,
            abs_max=abs_max,
            title=col_titles[4] if r == 0 else None,
        )

        if show_spectrum:
            ax = axes[r][5]
            for img, label, colour in (
                (lr, "LR", REFERENCE),
                (pred, "predicted", SERIES),
                (hr, "HR", INK),
            ):
                k, p = _radial_power_spectrum(img)
                ax.semilogy(k[1:], p[1:], label=label, color=colour, linewidth=0.9)
            if r == 0:
                ax.set_title(col_titles[5], loc="center", fontsize="medium", fontweight="normal")
            ax.set_xlabel("|k|")
            ax.set_ylabel(r"|F|$^2$")
            sparse_ticks(ax, 3)

    if show_spectrum:
        axes[0][-1].legend(
            loc="lower left", bbox_to_anchor=(1.0, 0.0), borderaxespad=0.3, handlelength=1.2
        )
    write_scores(out_path, scores)
    if metadata is not None:
        stamp_figure(fig, metadata)
    return save_plot(fig, out_path, formats=formats, dpi=dpi, metadata=metadata)
