import pytest
import torch

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
import spectramr.data.plane as tio
from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory

pytestmark = pytest.mark.usefixtures("plane_draws")



@pytest.fixture
def sample_subject():
    """A paired subject: degradations apply to ``input`` and leave ``target`` alone."""
    image = torch.rand(1, 64, 64, 32)
    return tio.Subject(
        input=tio.ScalarImage(tensor=image.clone()), target=tio.ScalarImage(tensor=image)
    )


def test_ghosting_integration(sample_subject):
    """Test RandomGhosting integration."""
    config = AugmentationConfigSchema(
        enabled=True,
        probability=1.0,  # Force application
        enable_ghosting=True,
        num_ghosts=(4, 10),
        ghosting_intensity=(0.5, 1.0),
    )
    pipeline = TorchIOAugmentationFactory.build(config)
    assert pipeline is not None

    transformed = pipeline(sample_subject)
    assert transformed.input.data.shape == sample_subject.input.data.shape
    assert torch.equal(transformed.target.data, sample_subject.target.data)
    assert not torch.allclose(transformed.input.data, sample_subject.input.data)


def test_spike_integration(sample_subject):
    """Test RandomSpike integration."""
    config = AugmentationConfigSchema(
        enabled=True,
        probability=1.0,
        enable_spike=True,
        num_spikes=3,
        spike_intensity=(0.5, 1.0),
    )
    pipeline = TorchIOAugmentationFactory.build(config)
    assert pipeline is not None

    # The declared count is exact, so every draw places three spikes and moves the input.
    torch.manual_seed(0)
    for _ in range(8):
        transformed = pipeline(sample_subject)
        assert transformed.input.data.shape == sample_subject.input.data.shape
        assert torch.equal(transformed.target.data, sample_subject.target.data)
        assert len(transformed.history[-1].spikes_positions["input"]) == 3
        assert not torch.allclose(transformed.input.data, sample_subject.input.data)


def test_anisotropy_integration(sample_subject):
    """Test RandomAnisotropy integration."""
    config = AugmentationConfigSchema(
        enabled=True,
        probability=1.0,
        enable_anisotropy=True,
        anisotropy_downsampling=(2.0, 2.0),
    )
    pipeline = TorchIOAugmentationFactory.build(config)
    assert pipeline is not None

    transformed = pipeline(sample_subject)
    assert transformed.input.data.shape == sample_subject.input.data.shape
    assert torch.equal(transformed.target.data, sample_subject.target.data)
    # Anisotropy blurs/pixelates in some dimensions
    assert not torch.allclose(transformed.input.data, sample_subject.input.data)


def test_multiple_augmentations(sample_subject):
    """Test chaining multiple augmentations."""
    config = AugmentationConfigSchema(
        enabled=True,
        probability=1.0,
        enable_ghosting=True,
        enable_spike=True,
        enable_anisotropy=True,
    )
    pipeline = TorchIOAugmentationFactory.build(config)
    assert isinstance(pipeline, tio.Compose)
    assert len(pipeline.transforms) == 3
