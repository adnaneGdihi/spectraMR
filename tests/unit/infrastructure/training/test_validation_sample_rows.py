"""``slice_rows``: a scored batch cut into one row per slice, batch-level values marked."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.core.metrics.sample_scores import PerSampleValue
from spectramr.infrastructure.training.validation_sample_rows import slice_rows

pytestmark = pytest.mark.unit


def test_each_row_gets_its_own_identifiers_and_slice_value() -> None:
    ids = {"subject_id": ["a", "b", "c"], "slice_index": torch.tensor([4, 5, 6]), "file_id": ""}
    psnr = PerSampleValue(20.0, torch.tensor([19.0, 20.0, 21.0], dtype=torch.float64))
    rows = slice_rows(3, ids, {"val_psnr": psnr})
    assert [r[0]["subject_id"] for r in rows] == [["a"], ["b"], ["c"]]
    assert [r[0]["slice_index"].tolist() for r in rows] == [[4], [5], [6]]
    assert all(r[0]["file_id"] == "" for r in rows)
    assert [float(r[1]["val_psnr"]) for r in rows] == [19.0, 20.0, 21.0]
    assert all(r[2] == () for r in rows)


def test_a_value_without_slices_is_left_empty_and_named_batch_level() -> None:
    """The SSDU val_loss draws one split for the whole batch: it is not any slice's value."""
    metrics = {
        "val_loss": torch.tensor(0.3),
        "val_zf_delta_psnr": 1.5,  # arithmetic on per-slice values returns a plain float
        "note": "x",
        "val_psnr": PerSampleValue(20.0, torch.tensor([19.0, 21.0])),
    }
    rows = slice_rows(2, {}, metrics)
    for _, cells, marked in rows:
        assert marked == ("val_loss", "val_zf_delta_psnr", "note")
        assert cells["val_loss"] == "" and cells["val_zf_delta_psnr"] == "" and cells["note"] == ""
        assert list(cells) == list(metrics), "column order is the batch's"


def test_a_nan_batch_value_is_nan_for_every_slice() -> None:
    rows = slice_rows(2, {}, {"val_x": NotApplicableSample("no_anatomy"), "val_y": math.nan})
    for _, cells, marked in rows:
        assert math.isnan(cells["val_x"]) and math.isnan(cells["val_y"]) and marked == ()


def test_slice_values_that_do_not_match_the_batch_raise() -> None:
    with pytest.raises(ValueError, match="3 slice values for a batch of 2"):
        slice_rows(2, {}, {"val_psnr": PerSampleValue(1.0, torch.ones(3))})
