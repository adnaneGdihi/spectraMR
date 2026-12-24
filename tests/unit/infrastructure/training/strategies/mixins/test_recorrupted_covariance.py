"""``recorrupted_covariance``: acquired-column support and the committed covariance."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.mixins.recorrupted_covariance import _support


def test_support_marks_the_acquired_columns() -> None:
    k = torch.zeros(1, 2, 3, 4, dtype=torch.complex64)
    k[..., 1] = 1
    assert _support(k).flatten().tolist() == [False, True, False, False]
