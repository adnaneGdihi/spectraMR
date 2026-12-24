"""The reporting dashboard shell: one page layout and theme for every HTML surface.

The campaign hub (:mod:`spectramr.infrastructure.reporting.hub`) and the figure catalog
render through it.
"""

from .shell import Section, render_page, write_plotly_asset

__all__ = ["Section", "render_page", "write_plotly_asset"]
