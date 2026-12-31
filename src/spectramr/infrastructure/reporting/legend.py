"""One legend, one palette: the clutter policy every report figure shares.

A figure carries its axes, panel letters and at most one legend; counts, tests and
provenance go to the sidecar or a table. ``arm_palette`` keeps an arm's colour fixed
across figures and ``shared_legend`` caps the entries so a many-arm figure stays legible.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from matplotlib.category import StrCategoryLocator
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from spectramr.core.design_tokens import CATEGORICAL, OVERFLOW

from .style import METHOD_COLOURS, colour_for

MAX_LEGEND_ENTRIES = 12
LEGEND_COLUMNS = 6

#: Redmean distance under which two hues are hard to tell apart as thin lines.
_TOO_CLOSE = 150.0


def _distance(a: str, b: str) -> float:
    """Perceptual ("redmean") distance of two hex colours; black to white is about 765."""
    (r1, g1, b1), (r2, g2, b2) = (
        [int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (a, b)
    )
    red = (r1 + r2) / 2
    return (
        (2 + red / 256) * (r1 - r2) ** 2
        + 4 * (g1 - g2) ** 2
        + (2 + (255 - red) / 256) * (b1 - b2) ** 2
    ) ** 0.5


def arm_palette(arms: Sequence[str]) -> dict[str, str]:
    """Colour per arm, stable across figures (registered methods keep their own colour)."""
    names = [str(arm) for arm in arms]
    taken = [METHOD_COLOURS[key] for n in names if (key := n.lower().strip()) in METHOD_COLOURS]
    if not taken:
        return {name: colour_for(name, i) for i, name in enumerate(names)}
    # a registered method's own blue beside the first free blue would read as one arm; clashing hues go last
    clash = {hue: any(_distance(hue, t) <= _TOO_CLOSE for t in taken) for hue in CATEGORICAL}
    free = iter(sorted(CATEGORICAL, key=clash.__getitem__))
    return {
        name: colour_for(name)
        if name.lower().strip() in METHOD_COLOURS
        else next(free, OVERFLOW)
        for name in names
    }


def collect_handles(axes: Iterable) -> tuple[list, list[str]]:
    """Unique ``(handle, label)`` pairs over ``axes`` in first-seen order, hidden labels dropped."""
    handles: list = []
    labels: list[str] = []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=False):
            if label and not label.startswith("_") and label not in labels:
                handles.append(handle)
                labels.append(label)
    return handles, labels


def legend_columns(labels: Sequence[str]) -> int:
    """Columns that keep the legend inside the figure: fewer for longer labels.

    A bottom legend wider than the axes widens the saved figure (``bbox: tight``) and shrinks
    the data, so the column count follows the longest label, not the entry count alone.
    """
    longest = max((len(str(label)) for label in labels), default=0)
    fit = 6 if longest <= 14 else 4 if longest <= 22 else 3 if longest <= 32 else 2
    return max(1, min(len(labels), fit, LEGEND_COLUMNS))


def shared_legend(
    fig,
    handles: Sequence,
    labels: Sequence[str],
    *,
    max_entries: int = MAX_LEGEND_ENTRIES,
) -> Legend | None:
    """One frameless legend under the panels, capped at ``max_entries``.

    Beyond the cap the tail collapses into a single ``+k more`` entry, so the legend
    never grows into the data region.
    """
    handles, labels = list(handles), list(labels)
    if not labels:
        return None
    if len(labels) > max_entries:
        hidden = len(labels) - (max_entries - 1)
        handles = [*handles[: max_entries - 1], Line2D([], [], linestyle="none")]
        labels = [*labels[: max_entries - 1], f"+{hidden} more"]
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=legend_columns(labels),
        frameon=False,
        borderaxespad=0.0,
    )


def reserve_legend_space(fig, pad_inches: float = 0.04) -> float:
    """Grow ``fig`` by its bottom legend's height; return the fraction to leave free below the axes.

    Reserving a fixed fraction squeezed the data when the legend had many rows on a short
    figure; adding the legend's own height keeps the axes at their designed size. Use it as
    ``fig.tight_layout(rect=(0, reserve_legend_space(fig), 1, 1))``.
    """
    if not fig.legends:
        return 0.0
    legend = fig.legends[-1]
    extra = legend.get_window_extent().height / fig.dpi + pad_inches
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, height + extra)
    return extra / (height + extra)


def _log_ticks(axis, n: int) -> None:
    """Powers of ten; 1-2-5 steps, then even steps, as the span gets too short for them."""
    lo, hi = sorted(axis.get_view_interval())
    if lo <= 0:
        return
    if np.floor(np.log10(hi)) - np.ceil(np.log10(lo)) >= 1:
        axis.set_major_locator(LogLocator(base=10, numticks=n + 1))
    else:
        steps = LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=n + 1)
        shown = [v for v in steps.tick_values(lo, hi) if lo <= v <= hi]
        axis.set_major_locator(steps if len(shown) >= 2 else MaxNLocator(nbins=n, min_n_ticks=2))
        axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def sparse_ticks(ax, n: int = 4, *, axes: str = "xy") -> None:
    """At most about ``n`` major ticks on each of ``axes``, on linear and log scales.

    An axis with fixed ticks is categorical and keeps every label. Call it after drawing:
    the log rule reads the axis limits.
    """
    for name in axes:
        axis = getattr(ax, f"{name}axis")
        if isinstance(axis.get_major_locator(), FixedLocator | StrCategoryLocator):
            continue
        if axis.get_scale() == "linear":
            axis.set_major_locator(MaxNLocator(nbins=n, min_n_ticks=2))
        elif axis.get_scale() == "log":
            _log_ticks(axis, n)


def quiet_axes(ax) -> None:
    """No grid, no top/right spines, whatever the active style says."""
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def cell_axes(ax) -> None:
    """Axes of a heatmap: no grid line through the cells, no frame, no tick marks."""
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
