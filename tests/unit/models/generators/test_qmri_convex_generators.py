"""The quantitative-map and convex generators stay registered under their names."""

import torch

from spectramr.models.generators.qmri_convex_generators import (
    DifferentiableConvexGenerator,
    QMRINetworkGenerator,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import MODEL_REGISTRY


def test_registered_to_the_new_module() -> None:
    populate_model_registry()
    assert MODEL_REGISTRY["qmri_network"]["class"] is QMRINetworkGenerator
    assert MODEL_REGISTRY["differentiable_convex"]["class"] is DifferentiableConvexGenerator


def test_qmri_forward_returns_the_requested_channels() -> None:
    out = QMRINetworkGenerator(base_features=8)(torch.randn(1, 2, 16, 16))
    assert out.shape[:2] == (1, 2)
