"""Sim2Rank's rank correlations rank through spectramr_io."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.meta_evaluation.rankers.sim2rank import (
    _spearman_midrank,
    _spearman_rho,
)
from tests.utils.select_spy import observe_select


def test_spearman_rho_uses_spectramr_io_and_matches_torch_without_ties() -> None:
    x = torch.tensor([0.1, 0.4, 0.2, 0.9, 0.7])
    y = torch.tensor([1.0, 3.0, 2.0, 5.0, 6.0])
    with observe_select() as calls:
        rho = _spearman_rho(x, y)
    assert calls.count("select:argsort") == 4
    rx = torch.argsort(torch.argsort(x.double())).double()
    ry = torch.argsort(torch.argsort(y.double())).double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    assert rho == pytest.approx(float((rx * ry).sum() / (rx.norm() * ry.norm())))


def test_tie_blind_ranks_follow_index_order_on_ties() -> None:
    # Tied x gets ranks in index order, so this value is now fixed rather than torch-defined.
    x = torch.tensor([1.0, 1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 1.0, 3.0, 4.0])
    assert _spearman_rho(x, y) == pytest.approx(0.8)  # ranks [0, 1, 2, 3] vs [1, 0, 2, 3]


def test_midrank_spearman_uses_spectramr_io() -> None:
    x = torch.tensor([1.0, 1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 1.0, 3.0, 4.0])
    with observe_select() as calls:
        rho = _spearman_midrank(x, y)
    assert calls == ["select:argsort", "select:argsort"]
    a = torch.tensor([0.5, 0.5, 2.0, 3.0]) - 1.5
    b = torch.tensor([1.0, 0.0, 2.0, 3.0]) - 1.5
    assert rho == pytest.approx(float((a * b).sum() / (a.norm() * b.norm())))
