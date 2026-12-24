"""inert_rungs flags a rung whose prefix budget equals the previous rung's."""

from spectramr.models.diffusion.offgrid_prefix_constants import (
    COVERAGE_NYQUIST,
    COVERAGE_ON_SAMPLE,
    inert_rungs,
)


def test_inert_rungs_marks_repeated_budgets() -> None:
    assert inert_rungs([100, 100, 50, 50, 25]) == [1, 3]
    assert inert_rungs([100, 50]) == []


def test_coverage_radii_are_ordered() -> None:
    assert COVERAGE_ON_SAMPLE < COVERAGE_NYQUIST
