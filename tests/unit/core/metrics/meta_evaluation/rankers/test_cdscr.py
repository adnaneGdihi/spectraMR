"""CDSCR's van der Waerden rank transform ranks through spectramr_io."""

from __future__ import annotations

import torch

from spectramr.core.metrics.meta_evaluation.rankers.cdscr import _rank_normal_score
from tests.utils.select_spy import observe_select


def test_rank_normal_score_uses_spectramr_io_and_ties_share_a_score() -> None:
    v = torch.tensor([0.3, 0.1, 0.3, 0.9, float("nan"), 0.5], dtype=torch.float64)
    with observe_select() as calls:
        z = _rank_normal_score(v)
    assert calls == ["select:argsort"]
    assert z[0] == z[2] and z[4] == 0.0
    ranks = torch.tensor([2.5, 1.0, 2.5, 5.0, 4.0], dtype=torch.float64)
    want = torch.special.erfinv(2 * (ranks - 0.5) / 5 - 1) * 2.0**0.5
    torch.testing.assert_close(z[[0, 1, 2, 3, 5]], want)
