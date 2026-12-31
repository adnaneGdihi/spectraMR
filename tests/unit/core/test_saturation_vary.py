"""The options that vary a saturation scan, in the library's terms."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.config.schemas.data.scanner_twin_head_motion import ScannerTwinHeadMotionSchema
from spectramr.core import saturation_vary
from spectramr.core.saturation_vary import choice_of, poses_of, spread_of

OFF = {"pool_cv": None, "pool_spatial_cv": None, "pool_length_mm": None, "motion": None,
       "table": None, "measured": None}  # fmt: skip


def _row(images=5, **options):
    return SimpleNamespace(**(OFF | options), scan=SimpleNamespace(images=images))


def test_options_left_off_ask_nothing_of_the_library(monkeypatch):
    monkeypatch.setattr(saturation_vary, "extension_submodule", None)
    assert choice_of(_row()) == spread_of(_row()) == poses_of(_row(), 3) == {}


def test_a_spread_is_passed_as_it_is_given():
    asked = {"pool_cv": "table", "pool_spatial_cv": {"white_matter": {"bound_ratio": 0.1}}}
    assert spread_of(_row(**asked)) == asked
    chosen = {"table": "noe_liu_2013", "measured": ("bound_ratio",)}
    assert choice_of(_row(**chosen)) == chosen


def test_the_poses_are_those_of_a_functional_run():
    from spectramr_io.functional_nuisance import HeadMotion, draw_poses

    sizes = {"walk_mm": 0.7, "walk_deg": 0.4, "jerk_rate": 0.5, "jerk_mm": 2.0, "step_mm": 0.0}
    found = poses_of(_row(motion=ScannerTwinHeadMotionSchema(**sizes)), 11)["poses"]
    np.testing.assert_array_equal(found, draw_poses(HeadMotion(**sizes), 5, 11))
    assert found.shape == (5, 3) and not found[0].any() and found[1:].any()


@pytest.mark.parametrize(
    ("ask", "option", "module"),
    [
        (spread_of, {"pool_cv": 0.1}, "pool_spread"),
        (choice_of, {"table": "standard"}, "pool_values"),
        (choice_of, {"measured": ("bound_ratio",)}, "pool_values"),
        (lambda r: poses_of(r, 0), {"motion": ScannerTwinHeadMotionSchema()}, "saturation_check"),
    ],
)
def test_a_library_without_the_option_is_named(ask, option, module, monkeypatch):
    def lacks(user, name, symbols):
        raise ImportError(f"{user} lacks {name}")

    monkeypatch.setattr(saturation_vary, "extension_submodule", lacks)
    with pytest.raises(ImportError, match=f"saturation.{next(iter(option))} lacks {module}"):
        ask(_row(**option))
