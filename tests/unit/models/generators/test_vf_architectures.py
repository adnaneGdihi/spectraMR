"""Constructor contract of the cascade-residual and deep-unfolding generators."""

from __future__ import annotations

import pytest

from spectramr.models.errors import ModelCreationError
from spectramr.models.factories.model_factory import ModelFactory
from spectramr.models.generators.vf_architectures import (
    CascadeResidualGenerator,
    DeepUnfoldingGenerator,
)
from spectramr.models.init_registry import populate_model_registry

# model_kwargs of experiment_115_cascade_residual and experiment_112_deep_unfolding.
CASCADE_ARM = {
    "features": [32, 64, 128, 256, 512],
    "num_cascades": 5,
    "blocks_per_cascade": 3,
    "residual_connection": True,
}
UNFOLDING_ARM = {
    "num_cascades": 8,
    "learnable_step_size": True,
    "prox_type": "learned",
}


@pytest.fixture(scope="module", autouse=True)
def _registry():
    populate_model_registry()


def test_the_arm_spellings_build_the_network_they_name() -> None:
    cascade = CascadeResidualGenerator(in_channels=1, out_channels=1, **CASCADE_ARM)
    assert len(cascade.cascades) == 5
    unfolding = DeepUnfoldingGenerator(in_channels=1, out_channels=1, **UNFOLDING_ARM)
    assert len(unfolding.step_sizes) == 8
    assert all(p.requires_grad for p in unfolding.step_sizes)


@pytest.mark.parametrize(
    ("cls", "kwargs", "match"),
    [
        (CascadeResidualGenerator, {"blocks_per_cascade": 4}, "disagrees with num_blocks"),
        (CascadeResidualGenerator, {"residual_connection": False}, "is not built"),
        (DeepUnfoldingGenerator, {"learnable_step_size": False}, "is not built"),
        (DeepUnfoldingGenerator, {"prox_type": "soft_threshold"}, "is not built"),
    ],
)
def test_a_value_the_network_does_not_build_raises(cls, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)


@pytest.mark.parametrize("cls", [CascadeResidualGenerator, DeepUnfoldingGenerator])
def test_an_unknown_keyword_is_not_absorbed(cls) -> None:
    with pytest.raises(TypeError):
        cls(not_a_parameter=1)
