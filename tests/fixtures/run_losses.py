"""The loss stack a run's director builds, for tests that construct a loss computer directly."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.training.builders.loss_builder import LossBuilder


def director_losses(config: Any, device: torch.device | str = "cpu") -> dict[str, nn.Module]:
    """``env.losses`` as ``TrainingEnvironmentDirector`` builds it (without its strategy check)."""
    return LossBuilder(config, torch.device(device)).build_reconstruction_losses().build()
