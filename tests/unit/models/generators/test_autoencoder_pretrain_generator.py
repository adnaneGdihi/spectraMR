import pytest

from spectramr.models.generators.autoencoder_pretrain_generator import (
    AutoencoderPretrainGenerator,
)


def test_volumes_are_refused_rather_than_built_from_2d_convolutions():
    with pytest.raises(ValueError, match="volume_latent_autoencoder"):
        AutoencoderPretrainGenerator(spatial_dims=3)
