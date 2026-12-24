"""The API mixin hands a given timestep to the host's model call and guards the rank."""

import pytest
import torch

from spectramr.models.generators.score_based_diffusion_api import ScoreBasedDiffusionApiMixin
from spectramr.models.generators.score_based_diffusion_generator import (
    ScoreBasedDiffusionGenerator,
)


class _Host(ScoreBasedDiffusionApiMixin):
    sde_type = None

    def _model_forward(self, x, t):
        return x + t.view(-1, 1, 1, 1)


def test_forward_with_timesteps_calls_the_model_wrapper() -> None:
    out = _Host().forward(torch.zeros(2, 1, 4, 4), torch.tensor([1.0, 2.0]))
    assert out[1].mean().item() == 2.0


def test_forward_refuses_a_non_4d_input() -> None:
    with pytest.raises(ValueError, match="4D"):
        _Host().forward(torch.zeros(4, 4), torch.tensor([1.0]))


def test_the_generator_inherits_the_mixin_surface() -> None:
    assert issubclass(ScoreBasedDiffusionGenerator, ScoreBasedDiffusionApiMixin)
    assert ScoreBasedDiffusionGenerator.forward is ScoreBasedDiffusionApiMixin.forward
