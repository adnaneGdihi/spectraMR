"""Figure 4.5: per-layer weight spectra of the last checkpoint (stable rank and power-law alpha).

One run: a bar per layer in each panel. Several runs: one dot per arm on each layer the arms
share. The shaded band marks the 2 <= alpha <= 6 range the heavy-tailed self-regularisation
literature reads as typical of a trained layer (a heuristic).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spectramr.infrastructure.reporting.legend import arm_palette, collect_handles, shared_legend
from spectramr.infrastructure.reporting.metadata import RunMetadata
from spectramr.infrastructure.reporting.palette import RULE, SERIES
from spectramr.infrastructure.reporting.plotters.distributions import _frame
from spectramr.infrastructure.reporting.style import column_width, use_default_style
from spectramr.infrastructure.reporting.weight_spectra import layer_spectra
from spectramr.infrastructure.reporting.weights import HAVE_SAFETENSORS, checkpoint_files

_MAX_ROW_LABELS = 24


def _last(run: Path) -> Path | None:
    files = checkpoint_files(run)
    best = [p for step, p in files if step is None]
    return best[0] if best else (files[-1][1] if files else None)


def _table(weight_runs: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for arm, run in weight_runs.items():
        path = _last(Path(run))
        if path is None:
            continue
        spectra, _skipped = layer_spectra(path)
        rows += [
            {"arm": arm, "layer": s.name, "stable_rank": s.stable_rank, "alpha": s.alpha}
            for s in spectra
        ]
    return pd.DataFrame(rows)


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    weight_runs: dict[str, Path] | None = None,
    formats=("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
    **_ignored,
) -> Path | None:
    if not weight_runs or not HAVE_SAFETENSORS:
        return None
    table = _table(weight_runs)
    if table.empty:
        return None
    arms = list(dict.fromkeys(table["arm"]))
    shared = [
        layer
        for layer in dict.fromkeys(table["layer"])
        if table.loc[table["layer"] == layer, "arm"].nunique() == len(arms)
    ]
    if not shared:
        return None
    use_default_style()
    import matplotlib.pyplot as plt

    width = column_width("double")
    height = min(9.0, max(2.4, 0.16 * len(shared) + 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True)
    ypos = {layer: i for i, layer in enumerate(shared)}
    palette = arm_palette([str(a) for a in arms])
    offsets = np.linspace(-0.25, 0.25, len(arms)) if len(arms) > 1 else [0.0]
    for ax, col, label in zip(
        axes, ("stable_rank", "alpha"), ("stable rank", "power-law alpha"), strict=True
    ):
        for off, arm in zip(offsets, arms, strict=True):
            part = table[(table["arm"] == arm) & table["layer"].isin(shared)]
            y = [ypos[layer] + off for layer in part["layer"]]
            if len(arms) == 1:
                ax.plot(part[col], y, "o", ms=3, color=SERIES)
            else:
                ax.plot(part[col], y, "o", ms=3, color=palette[str(arm)], label=str(arm))
        ax.set_xlabel(label)
        if col == "alpha":
            ax.axvspan(2, 6, color=RULE, alpha=0.5, lw=0, zorder=0)
    step = max(1, -(-len(shared) // _MAX_ROW_LABELS))
    axes[0].set_yticks(range(0, len(shared), step))
    axes[0].set_yticklabels([shared[i] for i in range(0, len(shared), step)])
    axes[0].invert_yaxis()
    if len(arms) > 1:
        shared_legend(fig, *collect_handles([axes[1]]))
    return _frame.finish(fig, out_path, formats, dpi, metadata)
