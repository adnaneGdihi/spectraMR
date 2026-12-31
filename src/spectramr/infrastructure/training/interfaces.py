from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class IOptimizerStepper(Protocol):
    """Encapsulates optimization policies like AMP, scaling, and clipping."""

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scales the loss for mixed precision."""
        ...

    def step(self, optimizer: torch.optim.Optimizer, loss: torch.Tensor | None = None) -> bool:
        """Steps the optimizer and updates any internal state (like GradScaler)."""
        ...

    def perform_backward(self, loss: torch.Tensor) -> None:
        """Performs backpropagation, handling scaling if necessary."""
        ...

    def zero_grad(self, optimizer: torch.optim.Optimizer) -> None:
        """Clears the gradients of the optimizer."""
        ...


    # we'll add more components as we implement them
