"""The ceiling's binding statistics count only bounded coefficients above the ceiling."""

import pytest
import torch

from spectramr.models.diffusion.kspace_process.magnitude_ceiling_stats import (
    binding_stats_from_mask,
    ceiling_bind_mask,
    ceiling_binding_stats,
)


def test_stats_from_mask_agree_with_the_direct_call() -> None:
    x = torch.zeros(1, 2, 2, 2)
    x[0, 0] = torch.tensor([[3.0, 0.5], [2.0, 0.1]])
    ceiling = torch.tensor([[[[1.0, 1.0], [float("inf"), 1.0]]]])
    frac, over = ceiling_binding_stats(x, ceiling)
    frac2, over2 = binding_stats_from_mask(*ceiling_bind_mask(x, ceiling))
    assert float(frac) == pytest.approx(1 / 3)
    assert float(over) == pytest.approx(3.0)
    assert float(frac2) == float(frac) and float(over2) == float(over)
