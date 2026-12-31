r"""Radial k-space error spectrum.

Azimuthally-averaged |F(pred) − F(target)| as a function of normalised
spatial frequency, log-y. Shows *where in frequency* a method fails —
low-frequency (contrast) vs high-frequency (detail). Uses the physics
SSOT centered FFT (``fft_ops.fft2c``), never raw ``torch.fft``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.legend import arm_palette, sparse_ticks
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.style import (
    column_width,
    save_figure,
    use_default_style,
)


def _radial_profile(err2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = err2d.shape
    cy, cx = h / 2.0, w / 2.0
    y, x = np.indices((h, w))
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(int)
    tbin = np.bincount(r.ravel(), err2d.ravel())
    nbin = np.bincount(r.ravel())
    radial = tbin / np.maximum(nbin, 1)
    # beyond min(h, w) / 2 an annulus is clipped to the corners and holds few samples
    full = int(min(h, w) // 2) + 1
    return np.arange(full) / (full - 1), radial[:full]


def _fft_mag(img: np.ndarray) -> np.ndarray:
    # Centred, orthonormal FFT via the physics SSOT (rule 2); a numpy fallback
    # would silently change both centring and scale.
    import torch

    from spectramr.infrastructure.physics.fft_ops import fft2c

    t = torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None]
    return torch.abs(fft2c(t))[0, 0].cpu().numpy()


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    cases=None,
    formats=("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    **_ignored,
) -> Path | None:
    if not cases:
        return None
    use_default_style()
    fig, ax = plt.subplots(figsize=(column_width("single"), column_width("single") * 0.75))
    # stored cases beyond best/median/worst all carry the rank "case"
    ranks = [str(case.get("rank", "case")) for case in cases]
    labels = [f"case {i + 1}" if rank == "case" else rank for i, rank in enumerate(ranks)]
    colours = arm_palette(labels)
    for case, label in zip(cases, labels, strict=True):
        err = np.abs(_fft_mag(case["prediction"]) - _fft_mag(case["target"]))
        freq, radial = _radial_profile(err)
        ax.plot(
            freq,
            radial + 1e-8,
            color=colours[label],
            label=label,
        )
    ax.set_yscale("log")
    sparse_ticks(ax)
    ax.set_xlabel("normalised spatial frequency")
    ax.set_ylabel("mean |Δ k-space|")
    if len(cases) > 1:
        ax.legend(loc="best")
    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0])
    if metadata is not None and primary is not None:
        write_sidecar(primary, metadata)
    return primary
