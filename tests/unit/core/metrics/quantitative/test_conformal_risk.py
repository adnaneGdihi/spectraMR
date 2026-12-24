"""The CRC radius is spectramr_io's k-th value, equal to the old descending-sort read."""

from __future__ import annotations

import math

import torch

from spectramr.core.metrics.quantitative.conformal_risk import conformal_risk_lambda
from tests.utils.select_spy import observe_kth_value


def test_radius_is_spectramr_io_kthvalue_and_matches_descending_sort() -> None:
    res = torch.tensor([[0.1, 0.4, 0.4], [0.2, 0.4, 0.9], [0.3, 0.05, 0.4], [0.7, 0.1, 0.2]])
    with observe_kth_value() as ranks:
        got = conformal_risk_lambda(res, alpha=0.3, loss_bound=1.0)
    assert ranks == [11]
    alpha_prime = 0.3 - 0.7 / 4
    k = max(0, min(math.floor(alpha_prime * 12), 11))
    assert got == float(res.reshape(-1).sort(descending=True).values[k])
