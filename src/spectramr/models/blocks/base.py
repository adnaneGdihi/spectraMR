"""Base Blocks Module
==================

Contains abstract base classes for architectural blocks.
"""

import torch
from torch import nn

from spectramr.models.interfaces.models import IModel


class BaseGANBlock(nn.Module, IModel):
    """Base class for all GAN blocks following SOLID principles."""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        """Returns the block name."""
        return self.__class__.__name__

    def get_parameter_count(self) -> int:
        """Returns the total number of parameters in the block."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the GAN block.

        This method must be implemented by all subclasses to define the
        block's specific behavior."""
        raise NotImplementedError(
            "Subclasses of BaseGANBlock must implement the `forward` method.",
        )
