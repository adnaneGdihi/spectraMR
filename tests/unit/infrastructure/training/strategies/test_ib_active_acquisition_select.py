"""The line-selection policy and knob reader moved out of ``ib_active_acquisition_strategy``."""

import pytest
import torch

from spectramr.infrastructure.training.strategies.ib_active_acquisition_select import (
    VALID_MODES,
    select_next_line,
)
from spectramr.infrastructure.training.strategies.ib_active_acquisition_strategy import (
    IBActiveAcquisitionStrategy,
)


def test_strategy_exposes_the_moved_policy() -> None:
    assert IBActiveAcquisitionStrategy.VALID_MODES is VALID_MODES
    assert IBActiveAcquisitionStrategy.select_next_line is select_next_line


def test_select_next_line_picks_an_unobserved_line_and_rejects_unknown_mode() -> None:
    observed = torch.tensor([True, False, False, True])
    est = torch.zeros(4)
    assert select_next_line(observed, est) in (1, 2)
    with pytest.raises(ValueError, match="unknown mode"):
        select_next_line(observed, est, mode="bogus")
