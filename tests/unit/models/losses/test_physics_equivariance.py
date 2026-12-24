"""``BlochEquivarianceResidual`` exposes no weight knob: its strategy owns the weight."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.losses.registry import create_loss


@pytest.mark.unit
def test_the_residual_is_the_unweighted_mse_and_a_weight_kwarg_raises() -> None:
    a, b = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
    out = create_loss("bloch_equivariance_residual")(a, b)
    assert torch.equal(out["loss"], F.mse_loss(a, b))
    assert torch.equal(out["bloch_equivariance_residual"], F.mse_loss(a, b))
    with pytest.raises(RuntimeError, match="unexpected keyword argument 'weight'"):
        create_loss("bloch_equivariance_residual", weight=2.0)
