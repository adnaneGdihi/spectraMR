"""A number or a range of a config, and the value a seed draws from it."""

import torch

from spectramr.core.ranges import between, bounds


def test_a_number_is_both_ends_and_a_range_is_drawn_from():
    assert bounds(3.0) == (3.0, 3.0) and bounds((1.0, 2.0)) == (1.0, 2.0)
    gen = torch.Generator().manual_seed(1)
    assert between(3.0, gen) == 3.0
    values = [between((1.0, 2.0), gen) for _ in range(20)]
    assert min(values) >= 1.0 and max(values) <= 2.0 and len(set(values)) == 20
