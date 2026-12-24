"""The decay bound targets unmeasured coefficients only."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.diffusion.reverse_decay_axis import build_decay_axis
from spectramr.models.diffusion.reverse_decay_bound import unmeasured_decay_bins

pytestmark = pytest.mark.unit


def test_target_excludes_measured_centre_and_unacquirable_lines() -> None:
    axis = build_decay_axis("row", 8, 8, torch.device("cpu"))
    obs = torch.zeros(1, 2, 8, 8)
    obs[..., 1, :] = 1.0
    acquirable = torch.ones(1, 1, 8, 8)
    acquirable[..., 7, :] = 0
    target = unmeasured_decay_bins(obs, obs, axis, acquirable)
    rows = target[0, 0].any(dim=-1)
    # Row 1 is measured, row 4 is the centre, row 7 is never acquired.
    assert rows.tolist() == [True, False, True, True, False, True, True, False]
    assert torch.equal(target[0, 0].all(dim=-1), rows)
