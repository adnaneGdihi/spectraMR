r"""Shared helpers for image-comparison figures (SR / C2C / failure gallery / fiducials).

* :func:`add_image_panel` -- an image in the shared style.
* :func:`add_residual_panel` -- a residual map on a *symmetric* colour scale with its bar.
* :func:`add_residual_histogram` -- the residual distribution on the same scale.
* :func:`write_scores` -- the per-case numbers, in a file beside the figure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from spectramr.infrastructure.reporting.legend import sparse_ticks
from spectramr.infrastructure.reporting.palette import REFERENCE, SERIES

# ──────────────────────────────────────────────────────────────────────
# Numerical helpers (paradigm-agnostic, work on any 2-D arrays)
# ──────────────────────────────────────────────────────────────────────


def l1(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(pred - ref).mean())


def psnr(pred: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((pred - ref) ** 2))
    if mse < 1e-12:
        return float("inf")
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def ssim_simple(pred: np.ndarray, ref: np.ndarray) -> float:
    """Single-value SSIM approximation (no sliding window).

    Sufficient for in-figure annotation; full SSIM should use the
    :mod:`spectramr.core.metrics` registry. Returns the standard luminance ×
    contrast × structure product on the entire image.
    """
    mu_x, mu_y = float(pred.mean()), float(ref.mean())
    sx, sy = float(pred.var()), float(ref.var())
    sxy = float(((pred - mu_x) * (ref - mu_y)).mean())
    L = 1.0
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sx + sy + c2)
    if den < 1e-12:
        return 0.0
    return float(num / den)


def case_scores(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """PSNR, global SSIM, L1, bias and residual spread of one case, for the scores file."""
    # Peak = max|ref|, the convention fiducial_check uses; a fixed 1.0 gave negative dB on
    # every magnitude image outside [0, 1].
    peak = float(np.abs(ref).max()) or 1.0
    residual = pred - ref
    return {
        "psnr": psnr(pred, ref, data_range=peak),
        "ssim_global": ssim_simple(pred, ref),
        "l1": l1(pred, ref),
        "bias": float(residual.mean()),
        "residual_std": float(residual.std()),
    }


def write_scores(out_path: str | Path, rows: list[dict]) -> None:
    """Per-case numbers beside the figure, as ``<stem>.scores.csv``; the image panels stay clean."""
    if rows:
        path = Path(out_path).with_suffix(".scores.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)


# ──────────────────────────────────────────────────────────────────────
# Panel builders
# ──────────────────────────────────────────────────────────────────────


def add_image_panel(
    ax,
    image: np.ndarray,
    *,
    title: str | None = None,
    row_label: str | None = None,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Render an image with consistent style.

    When ``vmin`` / ``vmax`` are not provided, the panel uses per-image
    [0.5, 99.5] percentile windowing. The previous defaults of
    ``vmin=0.0, vmax=1.0`` produced black panels for any caller that
    forgot to pre-normalize (e.g. raw IFFT-magnitude tensors with values
    in the hundreds — the May 2026 black-image regression).
    """
    if vmin is None or vmax is None:
        finite = image[np.isfinite(image)] if image.size else image
        if finite.size:
            lo = float(np.quantile(finite, 0.005))
            hi = float(np.quantile(finite, 0.995))
            if hi - lo < 1e-8:
                # Constant image → centre the colormap on the value
                lo, hi = lo - 0.5, hi + 0.5
        else:
            lo, hi = 0.0, 1.0
        if vmin is None:
            vmin = lo
        if vmax is None:
            vmax = hi
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    if title is not None:
        ax.set_title(title, loc="center", fontsize="medium", fontweight="normal")
    if row_label is not None:
        ax.set_ylabel(row_label)


def add_residual_panel(
    ax,
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    title: str | None = None,
    cmap: str = "RdBu_r",
    abs_max: float | None = None,
    add_colorbar: bool = True,
    fig=None,
) -> tuple[float, np.ndarray]:
    """Show signed residual with a *symmetric* colormap + colorbar.

    Returns ``(abs_max_used, residual)`` so callers can chain a
    histogram panel with the same scale.
    """
    residual = pred - ref
    if abs_max is None:
        abs_max = float(np.abs(residual).max())
        if abs_max < 1e-6:
            abs_max = 1e-6

    im = ax.imshow(
        residual,
        cmap=cmap,
        vmin=-abs_max,
        vmax=abs_max,
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    if title is not None:
        ax.set_title(title, loc="center", fontsize="medium", fontweight="normal")

    if add_colorbar and fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.ax.yaxis.set_major_locator(MaxNLocator(3))
        cb.outline.set_visible(False)

    return abs_max, residual


def add_residual_histogram(
    ax,
    residual: np.ndarray,
    *,
    abs_max: float | None = None,
    title: str | None = None,
    bins: int = 60,
    color: str = SERIES,
) -> None:
    """Histogram of residual values; its L1, bias and spread go to :func:`write_scores`.

    Pairs naturally with :func:`add_residual_panel` (use the same
    ``abs_max`` for shared x-axis range).
    """
    flat = residual.ravel().astype(np.float64)
    if abs_max is None:
        abs_max = float(np.abs(flat).max())
        if abs_max < 1e-6:
            abs_max = 1e-6

    ax.hist(
        flat,
        bins=bins,
        range=(-abs_max, abs_max),
        color=color,
        edgecolor="none",
        alpha=0.85,
    )
    ax.axvline(0.0, color=REFERENCE, lw=0.6, ls="--")
    ax.set_xlabel("residual")
    ax.set_yticks([])
    ax.set_xlim(-abs_max, abs_max)
    sparse_ticks(ax, 3, axes="x")
    if title is not None:
        ax.set_title(title, loc="center", fontsize="medium", fontweight="normal")
    # Keep frame minimal
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


__all__ = [
    "add_image_panel",
    "add_residual_histogram",
    "add_residual_panel",
    "case_scores",
    "l1",
    "psnr",
    "ssim_simple",
    "write_scores",
]
