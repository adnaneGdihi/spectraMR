"""``data.split.validation_fraction: 1`` scores every record, so no split may name its own part."""

from __future__ import annotations

import pytest

from tests.unit.data.plane_spec._settings import make_settings


@pytest.mark.parametrize(
    "split",
    [
        {"type": "loso", "holdout_site": "a"},
        {"type": "loso_subject", "loso_fold": 0},
        {"type": "subjects", "val_subjects": ["p"]},
        {"type": "manifest"},
        {"type": "random", "holdout_site": "a"},
        {"type": "auto", "test_sites": ["a"]},
    ],
)
def test_planted_a_whole_pool_beside_a_split_that_names_its_part_raises(split) -> None:
    """1 returned every record before the split rule was read, so the held-out part was lost."""
    with pytest.raises(ValueError, match="validation_fraction: 1 scores every record"):
        make_settings(data__split={**split, "validation_fraction": 1.0})


@pytest.mark.parametrize(("fraction", "whole"), [(1.0, True), (0.9, False), (0.0, False)])
def test_a_random_split_may_score_every_record(fraction: float, whole: bool) -> None:
    split = make_settings(
        data__split={"type": "random", "validation_fraction": fraction}
    ).data.split
    assert split.scores_every_record is whole
    assert "scores_every_record" not in split.model_dump()  # no config digest moves
