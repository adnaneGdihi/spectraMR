"""SPEC-LIFECYCLE-001 F5: the ``fisher_diagonal`` operation."""

import pytest
import torch
from torch import nn

from spectramr.config.schemas.checkpoint_ops.consolidation import FisherSchema
from spectramr.infrastructure.checkpoint_ops import fisher_diagonal as p

from ._consolidation_support import GraphStrategy, context, run_state


def _lin(w0: float, w1: float) -> nn.Linear:
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[w0, w1]]))
    return layer


def _loader() -> list[dict[str, torch.Tensor]]:
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [2.0, 1.0], [1.0, 3.0], [0.5, 0.5]])
    y = torch.tensor([[1.0], [0.0], [2.0], [1.0], [0.0], [1.0]])
    return [{"input": x[:3], "target": y[:3]}, {"input": x[3:], "target": y[3:]}]


def _reference(model: nn.Module) -> torch.Tensor:
    """Mean over the 6 samples of the squared gradient of 0.5 * (f(x) - y)^2."""
    total = torch.zeros_like(model.weight)
    n = 0
    for batch in _loader():
        for x, y in zip(batch["input"], batch["target"], strict=True):
            model.zero_grad()
            (0.5 * ((model(x) - y) ** 2).sum()).backward()
            total += model.weight.grad**2
            n += 1
    return total / n


def _run(states, loader=None):
    ctx = context(
        states, FisherSchema(num_samples=6), {"train": loader or _loader()}, _lin(0.0, 0.0)
    )
    return p.FisherDiagonal().run(ctx)


def test_the_diagonal_is_nonnegative_and_saved_under_ops_fisher_diagonal():
    result = _run([run_state(_lin(0.3, -0.2))])
    saved = result.state["ops"]["fisher_diagonal"]
    assert all((v >= 0).all() for v in saved["diag"].values())
    assert saved["num_samples"].item() == 6
    assert torch.allclose(saved["diag"]["weight"], _reference(_lin(0.3, -0.2)), atol=1e-6)
    assert result.report.trace >= 0


def test_the_fisher_is_computed_on_the_released_part_not_the_raw_weights():
    raw, winner = _lin(0.0, 0.0), _lin(1.5, -0.5)
    result = _run([run_state(raw, ema=winner, released_part="ema")])
    assert result.report.released_part_used == "ema"
    assert torch.allclose(
        result.state["ops"]["fisher_diagonal"]["diag"]["weight"],
        _reference(_lin(1.5, -0.5)),
        atol=1e-6,
    )


def test_a_batch_without_a_target_raises():
    with pytest.raises(p.MissingTargetError):
        _run([run_state(_lin(0.3, -0.2))], loader=[{"input": torch.ones(3, 2)}])


def test_the_diagonal_through_the_inference_strategy_equals_the_model_forward():
    model = _lin(0.0, 0.0)
    states = [run_state(_lin(0.3, -0.2))]
    ctx = context(
        states, FisherSchema(num_samples=6), {"train": _loader()}, model,
        forward=GraphStrategy(model).forward_tensor,
    )  # fmt: skip
    diag = p.FisherDiagonal().run(ctx).state["ops"]["fisher_diagonal"]["diag"]["weight"]
    assert diag.tolist() == [[0.9759374260902405, 0.9409375190734863]]  # pinned before the move


def test_the_reconstruction_inference_strategy_forward_is_differentiable():
    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy,
    )

    model = _lin(0.0, 0.0)
    forward = ReconstructionInferenceStrategy(model, torch.device("cpu"), {}).forward_tensor
    ctx = context(
        [run_state(_lin(0.3, -0.2))], FisherSchema(num_samples=6), {"train": _loader()}, model,
        forward=forward,
    )  # fmt: skip
    p.FisherDiagonal().run(ctx)


def test_a_strategy_forward_without_a_graph_raises_naming_the_strategy_class():
    class Detached:
        def __init__(self, model):
            self.model = model

        def forward_tensor(self, x):
            return self.model(x).detach()

    model = _lin(0.0, 0.0)
    ctx = context(
        [run_state(_lin(0.3, -0.2))], FisherSchema(num_samples=6), {"train": _loader()}, model,
        forward=Detached(model).forward_tensor,
    )  # fmt: skip
    with pytest.raises(p.NoGradientPathError, match="Detached"):
        p.FisherDiagonal().run(ctx)
