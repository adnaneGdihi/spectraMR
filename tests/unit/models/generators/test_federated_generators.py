"""The federated generators and the domain-adaptation blocks keep their shapes and registration."""

import torch

from spectramr.models.blocks.conv_bn import ConvInstanceNormGELU
from spectramr.models.generators.domain_adaptation_blocks import _SPADE
from spectramr.models.generators.federated_generators import (
    FederatedAdapter,
    FederatedLearningGenerator,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import MODEL_REGISTRY


def test_both_federated_models_stay_registered_to_their_new_home() -> None:
    populate_model_registry()
    assert MODEL_REGISTRY["federated_learning"]["class"] is FederatedLearningGenerator
    assert MODEL_REGISTRY["federated_adapter"]["class"] is FederatedAdapter


def test_federated_forward_keeps_the_spatial_shape() -> None:
    x = torch.randn(1, 2, 16, 16)
    assert FederatedLearningGenerator(base_features=8)(x).shape == (1, 2, 16, 16)


def test_blocks_forward() -> None:
    assert ConvInstanceNormGELU(2, 4)(torch.randn(1, 2, 8, 8)).shape == (1, 4, 8, 8)
    assert _SPADE(4, 2).gamma.out_channels == 4


def test_the_adapter_forward_runs_and_trains_every_adapter() -> None:
    """Regression: the adapters were indexed by backbone layer position, so the one
    after the first MaxPool expected 2x the channels and every forward raised."""
    model = FederatedAdapter(in_channels=2, out_channels=2, base_features=8, bottleneck=4)
    x = torch.randn(2, 2, 16, 16)
    out = model(x)
    assert out.shape == x.shape
    out.abs().mean().backward()
    for adapter in model.adapters:
        assert adapter[0].weight.grad is not None and adapter[0].weight.grad.abs().sum() > 0
