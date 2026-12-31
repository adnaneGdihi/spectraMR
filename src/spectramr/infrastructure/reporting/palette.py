"""Colour roles and colour maps for the matplotlib figures.

A plotter names the job a colour does (``TRAIN``, ``REFERENCE``, ``SEQUENTIAL``) instead of
a hex value, so every figure moves together. Arms and methods take their colour from
:func:`.legend.arm_palette`; image and error-map colour maps live with their panels.
"""

from __future__ import annotations

from typing import Final

from matplotlib.colors import LinearSegmentedColormap, to_rgb

from spectramr.core.design_tokens import CATEGORICAL, COLOURS, SEQUENTIAL_BLUE

_LIGHT = COLOURS["light"]

INK: Final = _LIGHT["ink"]
MUTED: Final = _LIGHT["muted"]  # secondary marks and in-panel notes
RULE: Final = _LIGHT["rule"]  # separators
REFERENCE: Final = "#8A93A1"  # zero, identity, threshold and equilibrium lines

SERIES: Final = CATEGORICAL[0]  # the only series of a panel
SECOND: Final = CATEGORICAL[1]  # the second series, or the flagged one
TRAIN: Final = SERIES
VALIDATION: Final = SECOND

GOOD: Final = _LIGHT["good"]
BAD: Final = _LIGHT["bad"]

#: One hue, light to dark: densities, magnitudes, ranks.
SEQUENTIAL: Final = LinearSegmentedColormap.from_list("spectramr_sequential", SEQUENTIAL_BLUE)
#: The same hue from a visible first step, for points and bins drawn on the white page.
DENSITY: Final = LinearSegmentedColormap.from_list("spectramr_density", SEQUENTIAL_BLUE[1:])


def text_on(rgba) -> str:
    """Ink or white, whichever reads better on a cell of colour ``rgba`` (WCAG contrast)."""

    def luminance(colour) -> float:
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in colour[:3]]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    cell = luminance(to_rgb(rgba))
    on_white = 1.05 / (cell + 0.05)
    on_ink = (max(cell, luminance(to_rgb(INK))) + 0.05) / (min(cell, luminance(to_rgb(INK))) + 0.05)
    return "white" if on_white > on_ink else INK


__all__ = [
    "BAD",
    "DENSITY",
    "GOOD",
    "INK",
    "MUTED",
    "REFERENCE",
    "RULE",
    "SECOND",
    "SEQUENTIAL",
    "SERIES",
    "TRAIN",
    "VALIDATION",
    "text_on",
]
