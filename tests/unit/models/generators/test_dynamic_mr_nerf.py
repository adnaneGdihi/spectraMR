"""The marker-conditioned NeRF reads the measured image."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from spectramr.models.generators.dynamic_mr_nerf import DynamicMRNeRF

_ARMS = Path(__file__).resolve().parents[4] / "experiments/inprogress"


def _model() -> DynamicMRNeRF:
    torch.manual_seed(0)
    return DynamicMRNeRF(
        in_channels=2,
        out_channels=2,
        num_frequencies=2,
        hidden_dim=16,
        num_layers=3,
        image_size=(12, 16),
        feature_dim=8,
    )


def test_output_depends_on_the_measurement() -> None:
    model = _model()
    marker = torch.zeros(1, 1)
    a, b = (model(torch.randn(1, 2, 12, 16), marker_signal=marker) for _ in range(2))
    assert (a - b).abs().max() > 1e-4


def test_feature_is_read_at_the_query_position() -> None:
    model = _model()
    x = torch.randn(1, 2, 12, 16, requires_grad=True)
    model(x)[0, :, 0, 0].sum().backward()
    reach = 1 + 2 + 4 + 8
    assert x.grad[0, :, 0, 0].abs().sum() > 0  # ty: ignore[not-subscriptable]
    assert x.grad[..., reach + 1 :].abs().sum() == 0  # ty: ignore[not-subscriptable]


def test_every_parameter_trains() -> None:
    model = _model()
    model(torch.randn(2, 2, 12, 16), marker_signal=torch.rand(2, 1)).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


@pytest.mark.parametrize(
    "arm",
    [
        "vf/experiment_vf_m10_dynamic_mr_nerf_v2.yaml",
        "physics_driven/experiment_pipeline_b_quantum_nerf.yaml",
    ],
)
def test_arms_take_the_scalar_marker_signal_of_the_strategy(arm: str) -> None:
    """The strategy supplies ``[B, 1]``; any other ``marker_dim`` fails in the first Linear."""
    kwargs = yaml.safe_load((_ARMS / arm).read_text())["model"]["model_kwargs"]
    assert kwargs["marker_dim"] == 1
