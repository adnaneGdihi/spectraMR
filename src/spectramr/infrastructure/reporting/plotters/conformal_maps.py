"""Pixelwise conformal coverage and width maps (SPEC-LIFECYCLE-001 U5).

Consumes a frame with columns ``row``, ``col``, ``coverage``, ``width`` (and optional boolean
``constant_width``); returns None when they are absent (advisory figure).
"""


from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import SEQUENTIAL
from spectramr.infrastructure.reporting.style import (
    column_width,
    save_figure,
    use_default_style,
)

_COLUMNS = {"row", "col", "coverage", "width"}


def frame_from_maps(maps) -> pd.DataFrame:
    """Long frame of a ``ConformalMaps`` (one host copy per run)."""
    h, w = maps.coverage.shape
    rows, cols = pd.MultiIndex.from_product([range(h), range(w)]).to_frame(index=False).values.T
    return pd.DataFrame(
        {
            "row": rows,
            "col": cols,
            "coverage": maps.coverage.reshape(-1).cpu().numpy(),
            "width": maps.width.reshape(-1).cpu().numpy(),
            "constant_width": maps.width_is_constant_by_construction,
        }
    )


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    formats=("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    **_ignored,
) -> Path | None:
    if df is None or df.empty or not set(df.columns) >= _COLUMNS:
        return None
    use_default_style()
    constant = bool(df["constant_width"].iloc[0]) if "constant_width" in df.columns else False
    fig, axes = plt.subplots(1, 2, figsize=(column_width("double"), column_width("single")))
    for ax, key, title in zip(
        axes, ("coverage", "width"), ("coverage", "interval width"), strict=True
    ):
        grid = df.pivot(index="row", columns="col", values=key).to_numpy()
        im = ax.imshow(grid, cmap=SEQUENTIAL)
        ax.set_title(title + (" (constant by construction)" if key == "width" and constant else ""))
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0])
    if metadata is not None and primary is not None:
        write_sidecar(primary, metadata)
    return primary
