"""What remains of ``models/model_compression.py``: distillation loss and the efficient architectures."""

import torch
import torch.nn as nn

from spectramr.models.model_compression import (
    CompressionConfig,
    EfficientUNet,
    KnowledgeDistillationManager,
)


def test_without_a_teacher_the_loss_is_the_plain_criterion():
    manager = KnowledgeDistillationManager(CompressionConfig())
    out, target = torch.randn(2, 3), torch.randn(2, 3)
    assert torch.equal(manager.distillation_loss(out, out, target, nn.functional.mse_loss), nn.functional.mse_loss(out, target))


def test_efficient_unet_keeps_the_spatial_shape():
    net = EfficientUNet(input_channels=1, output_channels=2, base_channels=4)
    assert net(torch.zeros(1, 1, 8, 8)).shape == (1, 2, 8, 8)


def test_the_retired_post_training_compressors_are_gone():
    import spectramr.models.model_compression as mc

    for name in ("QuantizationManager", "PruningManager", "ModelCompressionPipeline", "quantize_tensor_symmetric"):
        assert not hasattr(mc, name)
