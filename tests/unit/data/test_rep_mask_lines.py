"""``data/rep_mask_lines.py``: the one-dimensional ``(M1, M2)`` draw."""

from __future__ import annotations

import pytest
import torch

from spectramr.data import rep_mask_lines as mod
from spectramr.data.rep_mask_lines import VALID_MODES, draw_rep_masks


def test_the_mask_drawer_table_covers_exactly_the_valid_modes() -> None:
    """The second mask is drawn through a table keyed by mode; it must equal VALID_MODES."""
    assert set(mod._M2_BY_MODE) == set(VALID_MODES)


def test_an_unknown_mode_raises() -> None:
    support = torch.ones(32, dtype=torch.bool)
    with pytest.raises(ValueError, match="Unknown mode"):
        draw_rep_masks(support, acceleration=2.0, center_fraction=0.08, mode="x", keys=("a", 0, 0))


def test_an_acs_that_fills_the_budget_raises_instead_of_lowering_r() -> None:
    support = torch.ones(256, dtype=torch.bool)
    support[:31] = False
    support[226:] = False
    with pytest.raises(ValueError, match=r"ACS alone at R=9\.75"):
        draw_rep_masks(
            support, acceleration=16.0, center_fraction=0.08, mode="same", keys=("a", 0, 0)
        )
