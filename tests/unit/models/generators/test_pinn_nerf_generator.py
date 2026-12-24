"""PINN-NeRF generator: the registered rank matches the network that is built."""

import pytest
import torch

from spectramr.models.generators.pinn_nerf_generator import PINNNeRFGenerator
from spectramr.models.registry import get_model_capabilities


def _tiny() -> PINNNeRFGenerator:
    return PINNNeRFGenerator(
        in_channels=1, out_channels=1, features=[4, 4, 4], hidden_dim=8, num_layers=2, num_freqs=2
    )


def test_registration_declares_the_2d_rank_the_encoder_builds() -> None:
    assert get_model_capabilities("pinn_nerf").spatial_dims == (2,)


def test_a_2d_batch_keeps_its_shape() -> None:
    out = _tiny()(torch.randn(2, 1, 8, 8))
    assert out.shape == (2, 1, 8, 8)


def test_a_volume_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="pinn_nerf takes"):
        _tiny()(torch.randn(1, 1, 8, 8, 4))
