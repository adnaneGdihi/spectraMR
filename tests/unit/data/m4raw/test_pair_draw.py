"""The ordered repetition-pair draw (P16): uniform over k != j, keyed on (seed, pass, group).

CPU only, no files. The dataset-level checks (worker independence, resume, the
served target) live in ``test_m4raw_dataset.py``.
"""

from __future__ import annotations

import pickle
from collections import Counter

import pytest
from scipy.stats import chisquare

from spectramr.data.m4raw.pair_draw import (
    OrderedPairDraw,
    draw_ordered_pair,
    draw_repetition,
    ordered_pair_from_code,
)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_the_code_map_is_a_bijection_onto_ordered_pairs(n: int) -> None:
    pairs = [ordered_pair_from_code(n, u) for u in range(n * (n - 1))]
    assert set(pairs) == {(k, j) for k in range(n) for j in range(n) if k != j}
    assert len(set(pairs)) == len(pairs)


@pytest.mark.parametrize("n", [2, 3])
def test_draws_are_uniform_over_ordered_pairs(n: int) -> None:
    """Chi-square over 6e4 draws across groups and passes: no pair is favoured."""
    counts = Counter(
        draw_ordered_pair(n, seed=42, pass_index=p, group_index=g)
        for p in range(60)
        for g in range(1000)
    )
    assert set(counts) == {(k, j) for k in range(n) for j in range(n) if k != j}
    observed = [counts[pair] for pair in sorted(counts)]
    assert sum(observed) == 60_000
    assert chisquare(observed).pvalue > 1e-3
    # The input alone is uniform too (each k carries n-1 pairs).
    by_input = Counter(k for (k, _), c in counts.items() for _ in range(c))
    assert chisquare([by_input[k] for k in range(n)]).pvalue > 1e-3


def test_the_draw_is_a_function_of_seed_pass_and_group() -> None:
    a = draw_ordered_pair(3, seed=1, pass_index=2, group_index=5)
    assert a == draw_ordered_pair(3, seed=1, pass_index=2, group_index=5)
    draws = {
        (s, p, g): draw_ordered_pair(3, seed=s, pass_index=p, group_index=g)
        for s in range(3)
        for p in range(3)
        for g in range(20)
    }
    # Each key component changes the stream somewhere.
    assert any(draws[(0, p, g)] != draws[(1, p, g)] for p in range(3) for g in range(20))
    assert any(draws[(0, 0, g)] != draws[(0, 1, g)] for g in range(20))
    assert len({draws[(0, 0, g)] for g in range(20)}) > 1


def test_the_target_never_equals_the_input() -> None:
    for n in (2, 3, 5):
        for g in range(500):
            k, j = draw_ordered_pair(n, seed=7, pass_index=0, group_index=g)
            assert k != j and 0 <= k < n and 0 <= j < n


def test_a_draw_before_set_epoch_raises() -> None:
    draw = OrderedPairDraw(seed=3)
    with pytest.raises(RuntimeError, match="set_epoch"):
        draw(3, 0)
    draw.set_epoch(4)
    assert draw(3, 0) == draw_ordered_pair(3, 3, 4, 0)


def test_a_pickled_draw_keeps_its_seed_and_pass() -> None:
    """A worker unpickles the dataset after set_epoch and must draw what the parent would."""
    draw = OrderedPairDraw(seed=9)
    draw.set_epoch(2)
    clone = pickle.loads(pickle.dumps(draw))
    assert [clone(3, g) for g in range(10)] == [draw(3, g) for g in range(10)]


@pytest.mark.parametrize(("n", "u"), [(1, 0), (3, 6), (3, -1)])
def test_out_of_range_codes_raise(n: int, u: int) -> None:
    with pytest.raises(ValueError, match="M4Raw"):
        ordered_pair_from_code(n, u)


def test_negative_keys_raise() -> None:
    with pytest.raises(ValueError, match="seed"):
        OrderedPairDraw(seed=-1)
    with pytest.raises(ValueError, match="pass_index"):
        draw_ordered_pair(3, seed=0, pass_index=-1, group_index=0)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_single_repetition_draws_are_uniform(n: int) -> None:
    counts = Counter(
        draw_repetition(n, seed=42, pass_index=p, group_index=g)
        for p in range(60)
        for g in range(1000)
    )
    assert set(counts) == set(range(n))
    if n > 1:
        assert chisquare([counts[i] for i in range(n)]).pvalue > 1e-3


def test_the_single_repetition_draw_is_keyed_and_has_its_own_stream() -> None:
    assert draw_repetition(3, 1, 2, 5) == draw_repetition(3, 1, 2, 5)
    draws = {(s, p): [draw_repetition(3, s, p, g) for g in range(30)] for s in range(2) for p in range(2)}
    assert len({tuple(v) for v in draws.values()}) == 4  # seed and pass each change the stream
    # Not the pair stream's first index: the two draws are independent.
    assert [draw_repetition(3, 0, 0, g) for g in range(60)] != [
        draw_ordered_pair(3, 0, 0, g)[0] for g in range(60)
    ]


def test_a_single_repetition_draw_before_set_epoch_raises_and_pickles() -> None:
    draw = OrderedPairDraw(seed=3)
    with pytest.raises(RuntimeError, match="set_epoch"):
        draw.repetition(3, 0)
    draw.set_epoch(4)
    assert draw.repetition(3, 7) == draw_repetition(3, 3, 4, 7)
    clone = pickle.loads(pickle.dumps(draw))
    assert [clone.repetition(3, g) for g in range(10)] == [draw.repetition(3, g) for g in range(10)]


def test_a_repetition_draw_needs_a_repetition_and_a_valid_key() -> None:
    with pytest.raises(ValueError, match="n >= 1"):
        draw_repetition(0, 0, 0, 0)
    with pytest.raises(ValueError, match="group_index"):
        draw_repetition(3, 0, 0, -1)
