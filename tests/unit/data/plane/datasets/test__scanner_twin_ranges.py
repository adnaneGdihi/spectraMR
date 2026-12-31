"""One value out of a range or a list of ``data.scanner_twin``."""

import pytest
import torch

from spectramr.data.plane.datasets._scanner_twin_ranges import between, choice, span, whole


def test_a_number_takes_its_draw_like_a_range():
    a, b = (torch.Generator().manual_seed(3) for _ in range(2))
    assert between(2.0, a) == 2.0 and 1.0 <= between([1.0, 4.0], b) <= 4.0
    assert between((0.0, 1.0), a) == between((0.0, 1.0), b)


def test_the_ends_and_the_last_entry_are_reached():
    assert (span((1.0, 3.0), 0.0), span((1.0, 3.0), 1.0)) == (1.0, 3.0)
    assert span([1.0, 3.0], 0.25) == pytest.approx(1.5)
    assert [choice(["a", "b"], u) for u in (0.0, 0.49, 0.5, 1.0)] == ["a", "a", "b", "b"]


def test_every_whole_number_of_a_range_is_drawn():
    assert [whole((1.0, 3.0), u) for u in (0.0, 0.34, 0.67, 1.0)] == [1, 2, 3, 3]
    assert whole((1.2, 2.9), 0.9) == 2
