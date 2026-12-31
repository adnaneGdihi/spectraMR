r"""Contact sheet — a thumbnail montage of every emitted figure (the index)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd

from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.style import column_width, save_figure, use_default_style

#: Longest side of a thumbnail; a 600 dpi page of full-size figures runs to gigabytes.
_MAX_PIXELS = 1200


def _thumbnail(png: Path):
    image = mpimg.imread(png)
    step = max(1, -(-max(image.shape[:2]) // _MAX_PIXELS))
    return image[::step, ::step]


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    figure_dir=None,
    formats=("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    **_ignored,
) -> Path | None:
    out_path = Path(out_path)
    fig_dir = Path(figure_dir) if figure_dir is not None else out_path.parent
    pngs = sorted(p for p in fig_dir.glob("*.png") if p.stem != out_path.stem)
    if not pngs:
        return None
    use_default_style()
    images = [_thumbnail(png) for png in pngs]
    cols = min(max(3, round(len(images) ** 0.5)), len(images))
    rows = -(-len(images) // cols)
    cell = column_width("double") / cols
    # each row is as tall as its tallest figure, so wide figures do not float in blank cells
    heights = [
        cell * min(1.4, max(im.shape[0] / im.shape[1] for im in images[r * cols : (r + 1) * cols]))
        + 0.25
        for r in range(rows)
    ]
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(column_width("double"), sum(heights) + 0.3),
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": heights},
    )
    for ax, png, image in zip(axes.ravel(), pngs, images, strict=False):
        ax.imshow(image)
        ax.set_title(textwrap.fill(png.stem.replace("_", " "), 40))
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle("Figure index")
    if metadata is not None:
        stamp_figure(fig, metadata)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0])
    if metadata is not None and primary is not None:
        write_sidecar(primary, metadata)
    return primary
