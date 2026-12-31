import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.volume_latent_autoencoder import VolumeLatentAutoencoder


def test_reconstructs_a_volume_whose_depth_does_not_divide():
    model = VolumeLatentAutoencoder(base_channels=4, latent_channels=2).eval()
    out = model(torch.randn(1, 1, 8, 8, 27))
    assert out["reconstruction"].shape == (1, 1, 8, 8, 27)
    assert out["mu"].shape == (1, 2, 2, 2, 7)


def test_unknown_head_is_refused():
    with pytest.raises(ConfigurationError, match="decoder_head"):
        VolumeLatentAutoencoder(decoder_head="nerf")


@pytest.mark.parametrize(
    ("head", "key"), [("gaussian", "gaussians"), ("mesh", "occupancy"), ("conv", None)]
)
def test_primitives_follow_the_head(head, key):
    model = VolumeLatentAutoencoder(base_channels=4, latent_channels=2, decoder_head=head)
    out = model.primitives(torch.randn(1, 2, 2, 2, 2), (8, 8, 7))
    assert list(out) == ([key] if key else [])
    if head == "gaussian":
        assert out[key].shape == (8 * 8, 7)
    if head == "mesh":
        assert out[key].shape == (8, 8, 7)
