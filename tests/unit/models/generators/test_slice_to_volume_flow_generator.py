import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.slice_to_volume_flow_generator import (
    SliceToVolumeFlowGenerator,
    slice_mask,
)
from spectramr.models.generators.volume_latent_autoencoder import VolumeLatentAutoencoder

SIZE = {"base_channels": 4, "latent_channels": 2}


def _model(**kwargs):
    return SliceToVolumeFlowGenerator(**SIZE, width=8, observed_slices=3, sample_steps=2, **kwargs)


def test_slice_mask_keeps_both_ends():
    mask = slice_mask(torch.zeros(1, 1, 4, 4, 9), 3, 4)
    assert mask.flatten().tolist() == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_sample_keeps_the_observed_slices():
    model = _model().eval()
    x = torch.randn(1, 1, 8, 8, 11)
    out = model(x)
    assert out.shape == x.shape
    torch.testing.assert_close(model.observe(out), model.observe(x))


def test_stage_one_weights_load_and_freeze():
    model = _model()
    stage_one = VolumeLatentAutoencoder(**SIZE)
    model.load_autoencoder_state(stage_one.state_dict(), freeze=True, source="test")
    assert bool(model.autoencoder_loaded)
    assert not any(p.requires_grad for p in model.autoencoder.parameters())
    loss = model.flow_loss(torch.randn(1, 1, 8, 8, 8), torch.randn(1, 1, 8, 8, 8))
    loss.backward()
    assert torch.isfinite(loss)


def test_a_checkpoint_of_another_head_is_refused():
    other = VolumeLatentAutoencoder(**SIZE, decoder_head="gaussian")
    with pytest.raises(RuntimeError, match="decoder_head"):
        _model().load_autoencoder_state(other.state_dict(), freeze=True, source="test")


def test_a_contrast_model_requires_the_label():
    with pytest.raises(ValueError, match="contrast_idx"):
        _model(num_contrasts=2)(torch.randn(1, 1, 8, 8, 8))


def test_an_unfrozen_autoencoder_is_refused():
    """It would get no gradient from the flow loss."""
    with pytest.raises(ConfigurationError, match="trains no autoencoder"):
        _model(freeze_vae=False)
