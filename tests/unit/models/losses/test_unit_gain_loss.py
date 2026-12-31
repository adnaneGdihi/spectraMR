"""``unit_gain`` is zero at gain 1, (1 - a)^2 at gain a, and trains a gain."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.training.strategies.unit_gain_seam import change_forward_context
from spectramr.models.losses.registry import create_loss
from tests.unit.core.metrics.change_phantom import repetitions


class _Model:
    input_type = output_type = "kspace"


def _loss(scale: torch.Tensor | float) -> torch.Tensor:
    a, b, _ = (as_interleaved(v) for v in repetitions(2))
    context = change_forward_context({"unit_gain": None}, _Model, a, lambda x: scale * x)
    return create_loss("unit_gain")(scale * a, b, **context)


@pytest.mark.parametrize("scale", [1.0, 0.5, 1.4])
def test_value(scale: float) -> None:
    torch.manual_seed(0)
    assert float(_loss(scale)) == pytest.approx((scale - 1) ** 2, abs=2e-3)


def test_gradient_pushes_the_gain_up() -> None:
    scale = torch.tensor(0.5, requires_grad=True)
    _loss(scale).backward()
    assert scale.grad is not None
    assert float(scale.grad) == pytest.approx(-1.0, abs=0.05)


def test_it_raises_without_the_forward() -> None:
    a = as_interleaved(repetitions(1)[0])
    with pytest.raises(ValueError, match="change_forward"):
        create_loss("unit_gain")(a, a)
