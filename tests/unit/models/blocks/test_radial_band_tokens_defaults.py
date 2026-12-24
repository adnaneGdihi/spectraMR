"""The compounded ceiling is the per-site bound times the cohort's four up-steps."""

import pytest

from spectramr.models.blocks.radial_band_tokens_defaults import (
    COMPOUNDED_LOG_CEILING,
    DEFAULT_MAX_LOG_SCALE,
)


def test_default_bound_compounds_to_the_ceiling_over_four_up_steps() -> None:
    assert pytest.approx(COMPOUNDED_LOG_CEILING) == 4 * DEFAULT_MAX_LOG_SCALE
