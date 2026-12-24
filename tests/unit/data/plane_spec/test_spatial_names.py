import subprocess
import sys
from typing import Any

import pytest

from spectramr.data.plane_spec import spatial_names as sn


def test_every_supported_name_parses_and_unknown_ones_raise():
    assert [sn.parse_interpolation(n.upper()) for n in sn.INTERPOLATIONS] == list(sn.INTERPOLATIONS)
    # "cubic" was an alias of the bspline enum member, so it was never accepted.
    for bad in ("cubic", "spline9"):
        with pytest.raises(ValueError, match="supported values"):
            sn.parse_interpolation(bad)
    not_a_name: Any = 3
    with pytest.raises(TypeError):
        sn.parse_interpolation(not_a_name)


def test_to_tuple():
    assert sn.to_tuple(2, 3) == (2, 2, 2) and sn.to_tuple([1, 2], 3) == (1, 2)


def test_named_axes_map_to_negative_indices():
    ras = ("R", "A", "S")
    assert [sn.axis_name_to_index(ras, a) for a in ("Left", "A", "I", "top")] == [-3, -2, -1, -2]
    with pytest.raises(ValueError, match="not a valid anatomical axis"):
        sn.axis_name_to_index(ras, "X")


def test_the_plane_imports_without_simpleitk():
    code = "import sys; sys.modules['SimpleITK'] = None; import spectramr.data.plane"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
