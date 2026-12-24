"""The ``overview.png`` of a debug-snapshot trace: its stage previews, in recording order."""

from __future__ import annotations

import math
from pathlib import Path

import torch

__all__ = ["write_snapshot_overview"]

#: Inches: one tile's cell, the gap between images, and the room above an image for its label.
_TILE_W, _TILE_H = 2.6, 2.9
_GAP, _LABEL_H = 0.1, 0.3


def write_snapshot_overview(tiles: list[tuple[str, torch.Tensor]], path: Path) -> None:
    """Lay ``(label, preview)`` tiles out left to right, six per row, and save them.

    Each preview is a 2-D tensor already scaled to ``[0, 1]``.
    """
    if not tiles:
        raise ValueError("write_snapshot_overview needs at least one tile.")
    # A bare Figure, not pyplot: this runs on the snapshot writer thread, and pyplot's
    # figure registry is shared global state that the training thread's plots also use.
    from matplotlib.figure import Figure

    cols = min(6, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    fig = Figure(figsize=(_TILE_W * cols, _TILE_H * rows))
    # One Axes in inches: an Axes per tile builds ticks nobody sees and costs most of the figure.
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")
    for i, (label, img) in enumerate(tiles):
        row, col = divmod(i, cols)
        h, w = img.shape
        scale = min((_TILE_W - _GAP) / w, (_TILE_H - _GAP - _LABEL_H) / h)
        cx = (col + 0.5) * _TILE_W
        top = (rows - row) * _TILE_H - _GAP / 2 - _LABEL_H
        extent = (cx - scale * w / 2, cx + scale * w / 2, top - scale * h, top)
        ax.imshow(img.numpy(), cmap="gray", vmin=0.0, vmax=1.0, extent=extent)
        ax.text(cx, top + 0.04, label, fontsize=7, ha="center", va="bottom")
    ax.set(xlim=(0, _TILE_W * cols), ylim=(0, _TILE_H * rows), aspect="auto")
    from spectramr.infrastructure.reporting.style import save_plot

    save_plot(fig, path, dpi=110)
