"""The statistics and kind-table modules split from the held-out judges."""

from __future__ import annotations

import torch

from spectramr.core.metrics.heldout_ring_judge_sums import judge_statistics
from spectramr.core.metrics.heldout_sampler_judge_kinds import KINDS, SPREAD_BAND
from spectramr.core.metrics.ring_power import RINGS, SPLITS


def test_judge_statistics_has_the_split_feature_ring_shape() -> None:
    k = torch.complex(torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16))
    mask = torch.ones(1, 1, 16, 16)
    sums = judge_statistics(k, k, k, mask, acquirable=torch.ones(1, 16, 16, dtype=torch.bool))
    assert tuple(sums.shape) == (len(SPLITS), 4, len(RINGS))


def test_the_sampler_kind_table_holds_the_selector_and_the_band() -> None:
    assert {"selector", "rings_closed"} <= set(KINDS)
    assert SPREAD_BAND[0] < 1.0 < SPREAD_BAND[1]
