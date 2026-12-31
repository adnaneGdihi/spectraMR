from types import SimpleNamespace

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.slice_to_volume_flow_strategy import (
    SliceToVolumeFlowStrategy,
)
from spectramr.models.generators.slice_to_volume_flow_generator import (
    SliceToVolumeFlowGenerator,
)
from tests.utils.weight_table_stub import weight_table


def _strategy(generator):
    strategy = object.__new__(SliceToVolumeFlowStrategy)
    strategy.env = SimpleNamespace(generator=generator)
    strategy.loop_state = LoopState()
    strategy._loss_weight_table = weight_table({})
    return strategy


def _model():
    return SliceToVolumeFlowGenerator(
        base_channels=4, latent_channels=2, width=8, observed_slices=2, sample_steps=1
    )


def test_training_without_the_stage_one_weights_is_refused():
    x = torch.randn(1, 1, 8, 8, 8)
    with pytest.raises(ConfigurationError, match="vae_checkpoint_path"):
        _strategy(_model())._compute_losses_impl(x, x)


def test_the_measurement_is_the_sparse_slices_and_contrast_comes_from_the_context():
    model = _model().eval()
    strategy = _strategy(model)
    x = torch.ones(1, 1, 8, 8, 8)
    sparse = strategy.undersampled_input(x, {})
    assert sparse.sum() == 2 * 64
    out = strategy._validation_forward(sparse, {"contrast_idx": torch.tensor([0])})
    assert out.shape == x.shape
