"""Builder Pattern Infrastructure for Training

This module provides the Builder Pattern implementation for creating
training environments in spectraMR. The pattern eliminates 1,200+ lines
of duplication across 15+ training strategies.

Public API:
    - TrainingEnvironment: Immutable container for all training components
    - Builder: Abstract base class for all builders
    - ModelBuilder: Creates neural network models
    - OptimizationBuilder: Creates optimizers, schedulers, and gradient scalers
    - LossBuilder: Creates loss functions
    - TrainingEnvironmentDirector: Orchestrates all builders

Example:
    >>> from spectramr.infrastructure.training.builders import TrainingEnvironmentDirector
    >>> from spectramr.config.settings import TrainingSettings
    >>>
    >>> config = TrainingSettings.from_yaml("experiments/training/my_config.yaml")
    >>> director = TrainingEnvironmentDirector(config)
    >>> env = director.build_environment()
    >>>
    >>> # Access components
    >>> generator = env.models["generator"]
    >>> optimizer = env.optimizers["opt_g"]
    >>> l1_loss = env.losses["l1"]
"""

from .base import Builder
from .data_builder import DataBuilder
from .director import TrainingEnvironmentDirector
from .environment import TrainingEnvironment
from .loss_builder import LossBuilder
from .model_builder import ModelBuilder
from .optimization_builder import OptimizationBuilder

__all__ = [
    "Builder",
    "DataBuilder",
    "LossBuilder",
    "ModelBuilder",
    "OptimizationBuilder",
    "TrainingEnvironment",
    "TrainingEnvironmentDirector",
]
