"""Model Compression Utilities

Knowledge distillation and efficient architectures for MRI super-resolution models. Post-training
quantization and pruning live in ``checkpoint_ops/compress.py`` over ``models/quantization``.

Author: spectraMR Research Team
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.registry import register_model

logger = logging.getLogger(__name__)


@dataclass
class CompressionConfig:
    """Knowledge-distillation settings; quantization and pruning are checkpoint operations."""

    teacher_model: nn.Module | None = None
    distillation_temperature: float = 2.0
    distillation_alpha: float = 0.5


class KnowledgeDistillationManager:
    """Manages knowledge distillation for model compression."""

    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def distillation_loss(
        self,
        student_output: torch.Tensor,
        teacher_output: torch.Tensor,
        target: torch.Tensor,
        criterion: Callable,
    ) -> torch.Tensor:
        """Calculate distillation loss combining student-target and student-teacher losses.

        Args:
            student_output: Output from student model
            teacher_output: Output from teacher model
            target: Ground truth target
            criterion: Base loss function

        Returns:
            Combined distillation loss

        """
        if self.config.teacher_model is None:
            return criterion(student_output, target)

        # Hard loss (student vs target)
        hard_loss = criterion(student_output, target)

        # Soft loss (student vs teacher)
        with torch.no_grad():
            teacher_logits = self.config.teacher_model(target)

        # Temperature scaling
        T = self.config.distillation_temperature
        student_logits = student_output / T
        teacher_logits = teacher_logits / T

        # KL divergence loss
        soft_loss = F.kl_div(
            F.log_softmax(student_logits, dim=1),
            F.softmax(teacher_logits, dim=1),
            reduction="batchmean",
        ) * (T * T)

        # Combine losses
        alpha = self.config.distillation_alpha
        total_loss = alpha * soft_loss + (1 - alpha) * hard_loss

        return total_loss


class EfficientBlock(nn.Module):
    """EfficientBlock class."""

    def __init__(self, in_ch, out_ch, use_depthwise=False):
        super().__init__()
        if use_depthwise:
            # Depthwise separable convolution
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch),
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):
        return self.conv(x)


# Renamed from ``efficient_unet`` to break the collision with
# ``generators/efficient_unet.py:EfficientUNetGenerator``. The two
# classes are unrelated (this is a compression-pipeline lightweight
# UNet; the generator is a memory-efficient inverted-residual UNet).
# See TODO/audit/09_models_registry_generators.md §3.2.
@register_model(name="compression_efficient_unet", training_mode="compression")
class EfficientUNet(nn.Module):
    """EfficientUNet class."""

    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 1,
        base_channels: int = 64,
        use_depthwise: bool = False,
    ):
        super().__init__()
        self.encoder1 = EfficientBlock(input_channels, base_channels, use_depthwise)
        self.encoder2 = EfficientBlock(
            base_channels,
            base_channels * 2,
            use_depthwise,
        )
        self.decoder1 = EfficientBlock(
            base_channels * 2,
            base_channels,
            use_depthwise,
        )
        self.final = nn.Conv2d(base_channels, output_channels, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(F.max_pool2d(e1, 2))
        d1 = self.decoder1(
            F.interpolate(e2, scale_factor=2, mode="bilinear", align_corners=False),
        )
        return self.final(d1)


def create_efficient_architecture(
    input_channels: int = 1,
    output_channels: int = 1,
    base_channels: int = 64,
    use_depthwise: bool = False,
) -> nn.Module:
    """Create an efficient architecture with optional depthwise separable convolutions.

    Args:
        input_channels: Number of input channels
        output_channels: Number of output channels
        base_channels: Base number of channels
        use_depthwise: Whether to use depthwise separable convolutions

    Returns:
        Efficient model architecture

    """
    return EfficientUNet(
        input_channels=input_channels,
        output_channels=output_channels,
        base_channels=base_channels,
        use_depthwise=use_depthwise,
    )
