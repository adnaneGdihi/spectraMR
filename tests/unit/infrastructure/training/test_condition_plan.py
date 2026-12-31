"""Progress, capped shares, integer counts and one epoch's items."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.infrastructure.training.condition_plan import (
    capped_shares,
    draw_epoch,
    largest_remainder,
    progress_of,
)

#: cells: flat, improving, worsening, noisy below the threshold, unlearnable (high and flat)
HISTORY = [
    [0.0, 0.0, 0.0, 0.000, 2.0],
    [0.0, -0.2, 0.1, 0.005, 2.0],
    [0.0, -0.4, 0.2, 0.000, 2.0],
    [0.0, -0.6, 0.3, 0.005, 2.0],
]


def test_progress_is_the_absolute_slope_and_small_slopes_count_as_zero() -> None:
    p = progress_of(HISTORY, window=4, min_progress=0.01)
    assert p == pytest.approx([0.0, 0.2, 0.1, 0.0, 0.0])


def test_one_pass_gives_no_progress() -> None:
    assert progress_of(HISTORY[:1], 4, 0.01) == [0.0] * 5


def test_flat_and_unlearnable_cells_fall_to_the_floor_never_below() -> None:
    shares = capped_shares([0.0, 0.2, 0.1, 0.0, 0.0], floor_share=0.3, cell_cap=1.0)
    assert shares.sum() == pytest.approx(1.0)
    assert shares[[0, 3, 4]] == pytest.approx([0.06] * 3)
    assert shares[1] > shares[2] > shares[0]


def test_the_cap_spreads_the_excess_and_rises_to_one_over_k() -> None:
    shares = capped_shares([1.0, 0.0, 0.0, 0.0, 0.0], floor_share=0.3, cell_cap=0.25)
    assert shares.max() == pytest.approx(0.25)
    assert shares.sum() == pytest.approx(1.0)
    assert capped_shares([1.0, 0.0], 0.3, 0.25) == pytest.approx([0.5, 0.5])


def test_counts_sum_to_the_total() -> None:
    counts = largest_remainder(np.full(3, 1 / 3), 8, np.random.default_rng(0))
    assert counts.sum() == 8 and sorted(counts.tolist()) == [2, 3, 3]


def test_replay_draws_recorded_cells_only() -> None:
    items, replayed = draw_epoch(
        cells=[0, 1],
        shares=np.array([0.5, 0.5]),
        seen={2: {7: None}},
        n_items=10,
        retention_share=0.2,
        train_patients=3,
        rng=np.random.default_rng(1),
    )
    assert replayed == 2 and len(items) == 10
    assert sorted(items[items[:, 0] == 2].tolist()) == [[2, 7], [2, 7]]
    assert items[items[:, 0] != 2][:, 1].max() < 3
