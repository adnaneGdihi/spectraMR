"""Which scored ladders may publish under the cohort's ``_mean`` key."""

from __future__ import annotations

import pytest
from spectramr_baselines._cohort_seam import scores_the_default_cascade

from spectramr.core.cascade_levels import CASCADING_LEVELS


@pytest.mark.parametrize(
    "levels",
    [list(CASCADING_LEVELS), list(reversed(CASCADING_LEVELS)), [8, 2, 32], [2.0, 8.0, 32.0]],
)
def test_the_default_levels_in_any_order_are_complete(levels) -> None:
    assert scores_the_default_cascade(levels)


@pytest.mark.parametrize("levels", [[2], [2, 8], [2, 8, 32, 32], [2, 8, 16], []])
def test_a_narrower_or_different_ladder_is_partial(levels) -> None:
    assert not scores_the_default_cascade(levels)
