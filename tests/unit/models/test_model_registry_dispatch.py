import torch
import torch.nn as nn

from spectramr.models.interfaces import IDiscriminator, IGenerator
from spectramr.models.losses.registry import create_loss, register_loss
from spectramr.models.registry import MODEL_REGISTRY, get_model_class, register_model


# Create dummy models for testing
class DummyGenerator(nn.Module, IGenerator):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


class DummyDiscriminator(nn.Module, IDiscriminator):
    def __init__(self, in_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x, target=None):
        return self.conv(x).mean()


# Test ModelRegistry registration
def test_model_registry_registration():
    """Test that @register_model correctly adds models to the registry."""
    # Temporarily clean up registry if 'test_gen' exists
    if "test_gen" in MODEL_REGISTRY:
        del MODEL_REGISTRY["test_gen"]

    @register_model("test_gen", "test_mode")
    class TestGen(DummyGenerator):
        pass

    assert "test_gen" in MODEL_REGISTRY
    assert MODEL_REGISTRY["test_gen"]["mode"] == "test_mode"
    assert get_model_class("test_gen") is TestGen


def test_loss_registry_and_creation():
    """Test loss registration and creation via registry."""

    @register_loss("dummy_loss")
    class DummyLoss(nn.Module):
        def __init__(self, weight=1.0):
            super().__init__()
            self.weight = weight

        def forward(self, pred, target):
            return torch.nn.functional.mse_loss(pred, target) * self.weight

    loss_fn = create_loss("dummy_loss", weight=2.5)
    assert isinstance(loss_fn, nn.Module)
    assert loss_fn.weight == 2.5
