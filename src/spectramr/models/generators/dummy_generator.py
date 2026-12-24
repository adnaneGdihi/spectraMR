"""Dummy Generator for Testing
===========================

Minimal implementation of IGenerator for fast smoke testing.
"""

import torch
import torch.nn as nn

from spectramr.models.initialization import builds_layers_lazily
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


@builds_layers_lazily("proj3d is built on the first 5-D forward")
@register_model(name="dummy", training_mode="experimental")
class DummyGenerator(IGenerator, nn.Module):
    """Minimal generator that projects channels using 1x1 convolution.

    Used for:
    - Smoke tests
    - Pipeline validation
    - CI/CD checks
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Simple 1x1 convolution to match channel dimensions
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    @property
    def name(self) -> str:
        return "dummy_generator"

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # Handle 2D and 3D inputs (treat 3D as batch of 2D or use Conv3d if strictly needed)
        # For simplicity in "dummy", we assume 2D (B, C, H, W) mostly.
        # If input is (B, C, D, H, W), we might need to handle it.

        if x.ndim == 5:
            # (B, C, D, H, W) -> Proj (B, C, D, H, W) via Conv3d or reshaping
            # Let's just use Conv3d for 5D input dynamically if needed, or simple projection
            if not hasattr(self, "proj3d"):
                self.proj3d = nn.Conv3d(self.in_channels, self.out_channels, kernel_size=1).to(
                    x.device
                )
            return self.proj3d(x)

        return self.proj(x)

    def generate(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate samples from input (alias for forward in dummy)."""
        return self.forward(x, **kwargs)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        # Preserves spatial dims, changes channels
        dims = list(input_shape)
        dims[1] = self.out_channels
        return tuple(dims)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
