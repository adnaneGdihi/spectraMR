"""Colour roles, colour maps and the style sheets that repeat the token palette."""

import matplotlib as mpl
import pytest
from matplotlib.colors import to_hex

from spectramr.core.design_tokens import CATEGORICAL
from spectramr.infrastructure.reporting import palette
from spectramr.infrastructure.reporting.style import use_default_style


@pytest.mark.parametrize("name", ["nature", "ieee", "poster", "slides"])
def test_every_style_cycles_the_validated_hues(name):
    use_default_style(name)
    try:
        cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        assert [to_hex(c if c.startswith("#") else f"#{c}") for c in cycle] == list(CATEGORICAL)
    finally:
        use_default_style("nature")


def test_text_reads_against_dark_and_light_cells():
    assert palette.text_on(palette.SEQUENTIAL(1.0)) == "white"
    assert palette.text_on(palette.SEQUENTIAL(0.0)) == palette.INK
    assert palette.text_on("white") == palette.INK and palette.text_on("black") == "white"


def test_density_never_starts_at_the_page_colour():
    assert max(palette.DENSITY(0.0)[:3]) < max(palette.SEQUENTIAL(0.0)[:3])
