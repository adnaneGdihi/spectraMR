"""Generator Protocols - Static Polymorphism
==========================================

This module defines Protocol classes for generators to enable static
polymorphism, avoiding vtable lookup costs and enabling compile-time
type verification.

Compliance:
- perf_design.md: Static Polymorphism via Protocols
- restruct.md: Interface Segregation
- unit-test.md: Strict type annotations
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    pass


@runtime_checkable
class IGeneratorProtocol(Protocol):
    """Protocol for generator models.

    Using `typing.Protocol` instead of ABC enables static polymorphism,
    avoiding virtual method dispatch overhead at runtime.

    Attributes:
        name: Human-readable identifier for the generator.

    Methods:
        forward: Core tensor transformation (training).
        generate: Inference-time generation.
        get_output_shape: Calculate output dimensions.
        get_parameter_count: Count trainable parameters.
    """

    @property
    def name(self) -> str:
        """Returns the model name."""
        ...

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        """Forward pass through the model.

        Args:
            x: Input tensor of shape (B, C, H, W) or (B, C, D, H, W).
            *args: Variable positional arguments.
            **kwargs: Variable keyword arguments.

        Returns:
            Output tensor.
        """
        ...

    def generate(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Generate samples from input.

        Args:
            x: Input tensor (conditioning or latent).
            **kwargs: Generation-specific arguments.

        Returns:
            Generated tensor.
        """
        ...

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Calculate output shape for given input shape.

        Args:
            input_shape: Shape of input tensor.

        Returns:
            Shape of output tensor.
        """
        ...

    def get_parameter_count(self) -> int:
        """Returns the total number of trainable parameters."""
        ...


__all__ = [
    "IGeneratorProtocol",
]
