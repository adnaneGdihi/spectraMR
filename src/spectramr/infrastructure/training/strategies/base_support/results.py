"""Loss result container and the training-error and warm-up constants the strategies share."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.cuda import OutOfMemoryError as CudaOutOfMemoryError


@dataclass
class LossResult:
    """Typed container for loss computation results."""

    losses: dict[str, torch.Tensor]
    metrics: dict[str, float] | None = None
    g_total_loss: torch.Tensor | None = None

    def to_dict(self) -> dict[str, torch.Tensor]:
        """Return losses dict for backward pass."""
        return self.losses

    def get_scalar(self, key: str, default: float = 0.0) -> float:
        """Safely get scalar value from metrics."""
        if self.metrics is None:
            return default
        return self.metrics.get(key, default)


# Tuple of exceptions treated as expected training-time failures
HANDLED_TRAINING_ERRORS = (RuntimeError, ValueError, CudaOutOfMemoryError)


#: An iteration past every declared warm-up, for a setup-time check of the declared weight.
PAST_WARMUP = 1_000_000
