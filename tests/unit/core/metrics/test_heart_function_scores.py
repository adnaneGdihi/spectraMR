"""Ejection fraction and area change read off class maps whose cells are counted by hand."""

import pytest
import torch

from spectramr.core.metrics.heart_function_scores import HEART_SCORES, heart_scores
from spectramr.core.metrics.metric_directions import resolve_direction


def _maps(cells):
    """``[1, frame-slice, 4, 5]``: so many cells of the cavity, one of them an infarct where there are two."""
    out = torch.full((1, len(cells), 20), 2)
    for i, n in enumerate(cells):
        out[0, i, :n] = 1
        out[0, i, : n // 2] = 4
    return out.unflatten(2, (4, 5))


def test_the_errors_are_in_percentage_points_of_the_stated_values():
    stated = {
        "ejection_fraction": torch.tensor([0.5]),
        "fractional_area_change": torch.tensor([0.4]),
    }
    truth, found = _maps([4, 10, 6, 2, 5, 3]), _maps([4, 10, 6, 2, 8, 2])
    got = heart_scores(found, truth, **stated)
    assert set(got) == set(HEART_SCORES)
    assert got["val_ejection_fraction_floor"] == pytest.approx(0.0)
    assert got["val_ejection_fraction_error"] == pytest.approx(10.0)
    assert got["val_fractional_area_change_floor"] == pytest.approx(10.0)
    assert got["val_fractional_area_change_error"] == pytest.approx(20.0)


def test_one_slice_gives_no_ejection_fraction_and_an_empty_map_no_infinity():
    stated = {
        "ejection_fraction": torch.tensor([0.5]),
        "fractional_area_change": torch.tensor([0.4]),
    }
    got = heart_scores(_maps([0, 0]), _maps([10, 6]), **stated)
    assert set(got) == {"val_fractional_area_change_error", "val_fractional_area_change_floor"}
    assert got["val_fractional_area_change_error"] == pytest.approx(40.0)
    assert got["val_fractional_area_change_floor"] == pytest.approx(0.0, abs=1e-4)


def test_the_best_checkpoint_may_be_chosen_by_an_error():
    assert all(resolve_direction(k) is False for k in HEART_SCORES if k.endswith("_error"))
