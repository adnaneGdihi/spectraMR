"""``padnet_step`` holds the target combination the PaDNet strategy delegates to."""

import torch

from spectramr.infrastructure.training.strategies.padnet_step import magnitude_target


def test_only_an_even_channel_real_target_is_combined() -> None:
    odd = torch.rand(1, 1, 4, 4)
    assert magnitude_target(odd) is odd

    pairs = torch.tensor([3.0, 4.0]).view(1, 2, 1, 1)
    assert magnitude_target(pairs).item() == 5.0
