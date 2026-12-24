"""The abstract step strategy ``BaseTrainingStrategy`` extends."""

from __future__ import annotations

from abc import ABC
from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.mixins.batch_preparation import (
    BatchPreparationMixin,
)
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.strategies.mixins.validation import ValidationMixin


class TrainingStepStrategy(ABC, MetricsMixin, BatchPreparationMixin, ValidationMixin):
    """Abstract base class for different training task strategies.

    This class provides foundational functionality for all training strategies,
    including batch preparation, validation, and perceptual loss computation.
    It follows the Template Method design pattern where subclasses implement
    strategy-specific loss computation logic.

    Attributes:
        logging_service: Service for structured logging operations.
        env: Training environment containing configuration and services.
        state: Training state object (legacy, prefer env).
        device: PyTorch device for tensor operations (CPU or CUDA).

    Note:
        This class should not be instantiated directly. Instead, use concrete
        strategy implementations like GANTrainingStrategy, DiffusionTrainingStrategy, etc.

    Example:
        >>> from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
        >>> strategy = GANTrainingStrategy(env=training_env)
        >>> losses = strategy.train_step(batch, epoch=0)
    """

    logging_service: Any  # Typed as Any to avoid circular imports, but effectively ILoggingService

    def __init__(
        self,
        env: TrainingEnvironment,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        """Initialize training step strategy.

        Args:
            env: Training environment containing all components (REQUIRED).
                Built by TrainingEnvironmentDirector.
            **kwargs: Additional keyword arguments (for logging_service injection).

        Raises:
            TypeError: If env is None or not a TrainingEnvironment.

        Note:
            Phase 2 Migration: This method now requires TrainingEnvironment.
            The legacy state= parameter has been removed. All strategies must
            use the frozen TrainingEnvironment from builders.environment.
        """
        if env is None:
            raise TypeError(
                "env is required. Use TrainingEnvironmentDirector to build environment. "
                "Legacy state= parameter removed in Phase 2 migration. "
                "See docs/MIGRATION_PHASE2.md for migration guide."
            )

        # Duck typing check: Accept any object with required attributes (test-friendly)
        required_attrs = ["device", "config", "models"]
        missing = [attr for attr in required_attrs if not hasattr(env, attr)]
        if missing:
            raise TypeError(
                f"env must have attributes: {', '.join(required_attrs)}. "
                f"Missing: {', '.join(missing)}. "
                "Use TrainingEnvironmentDirector to build environment."
            )

        self.env = env
        self.state = env
        self.device = env.device
        self._telemetry_logged = False
        # WS-3 PR-3: the mutable live-iteration seam. The training loop assigns
        # this once and advances ``loop_state.iteration`` each step; strategies
        # read it instead of the frozen, perpetually-zero ``env.step``. Defaults
        # to iteration 0 so direct construction (tests / scripting) is safe.
        self.loop_state = LoopState()

    @property
    def generator_model(self) -> nn.Module:
        """Access the generator model (nn.Module) from environment.

        Returns:
            nn.Module: The generator neural network model.

        Raises:
            AttributeError: If generator cannot be resolved from environment.

        Note:
            Phase 2: Simplified to use env.generator only (no fallback).
            TrainingEnvironment.generator is a property that returns models["generator"].
        """
        return self.env.generator

    @property
    def discriminator_model(self) -> nn.Module | None:
        """Access the discriminator model (nn.Module) from environment.

        Returns:
            Optional[nn.Module]: The discriminator model, or None if not used.

        Note:
            Phase 2: Simplified to use env.discriminator only (no fallback).
            TrainingEnvironment.discriminator returns models.get("discriminator").
        """
        return self.env.discriminator
