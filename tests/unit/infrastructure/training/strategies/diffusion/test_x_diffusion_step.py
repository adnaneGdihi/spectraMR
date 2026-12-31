"""``DeclaredObjective``: X-Diffusion's whole objective is the declared losses."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.diffusion.x_diffusion_step import (
    DeclaredObjective,
)
from tests.utils.weight_table_stub import weight_table


def test_a_loss_at_weight_zero_keeps_the_total_differentiable() -> None:
    pred = torch.ones(1, requires_grad=True)
    objective = DeclaredObjective(weight_table({"l2": 0.0}), {})
    out = objective.compute(pred, torch.zeros(1), losses_dict={"l2": torch.nn.MSELoss()})
    assert out.total == 0 and out.total.requires_grad
    assert out.components["l2"] == 1 and not out.components["l2"].requires_grad


def test_no_declared_loss_is_refused() -> None:
    with pytest.raises(ValueError, match="no declared loss"):
        DeclaredObjective(weight_table({}), {}).compute(torch.ones(1), torch.ones(1))
