"""Source retention over per-slice rows (SPEC-LIFECYCLE-001 F5, F12)."""

import pandas as pd
import pytest

from spectramr.infrastructure.orchestration.campaign_source_retention import _pair
from spectramr.infrastructure.reporting.per_slice import SLICE_KEY, SlicePass

pytestmark = pytest.mark.unit


def _pass(values):
    rows = [(f"s{i}", c, i, 0, v) for i, (c, v) in enumerate(values)]
    frame = pd.DataFrame(rows, columns=[*SLICE_KEY, "val_psnr"]).set_index(list(SLICE_KEY))
    return SlicePass(frame, 1, "last", 0, ())


def test_pairs_are_scored_per_contrast_and_pooled_against_the_parent():
    passes = {
        "parent": _pass([("t1", 30.0), ("t2", 30.0)]),
        "adapt": _pass([("t1", 29.0), ("t2", 30.0)]),
    }
    cols = {("adapt", "psnr"): "val_psnr", ("parent", "psnr"): "val_psnr"}
    p = _pair("adapt", "parent", None, ["psnr"], passes, cols)
    assert p.cells["psnr"]["all"] == (30.0, 29.5)
    assert p.cells["psnr"]["t1"] == (30.0, 29.0)


def test_a_missing_parent_or_unloaded_metric_is_unobtainable_not_filled():
    cols = {("adapt", "psnr"): "val_psnr"}
    p = _pair("adapt", "parent", None, ["psnr"], {}, cols)
    assert not p.cells and "not loaded" in p.unobtainable["psnr"]["all"]
    q = _pair("adapt", None, "no parent", ["psnr"], {}, cols)
    assert q.unobtainable["psnr"]["all"] == "no parent"
