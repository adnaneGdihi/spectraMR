"""Infrastructure Service Interfaces
================================

This module defines interfaces for infrastructure services following SOLID principles.
Each interface represents a single responsibility.
"""

import logging as stdlib_logging
from abc import ABC, abstractmethod
from typing import Any

import torch

from spectramr.domain.entities.data.types import TensorDict

# Import ICheckpointService from its dedicated module
from spectramr.domain.interfaces.checkpoint_service_interface import ICheckpointService

__all__ = [
    "ICheckpointService",
    "IDeviceService",
    "ILoggingService",
    "IMetricsService",
]


class ILoggingService(ABC):
    """Interface for logging operations.

    ### Logging Interface
    ```mermaid
    classDiagram
        class ILoggingService {
            <<interface>>
            +setup(log_dir, log_level)
            +get_logger(name)
            +log_info(message)
            +log_warning(message)
            +log_error(message)
            +log_critical(message)
            +log_debug(message)
        }
    ```
    """

    @abstractmethod
    def setup(
        self,
        log_dir: str,
        log_level: str = "INFO",
        config: dict[str, Any] | None = None,
    ) -> None:
        """Set up the logger."""

    @abstractmethod
    def get_logger(self, name: str) -> stdlib_logging.Logger:
        """Get a logger instance."""

    @abstractmethod
    def open_tensorboard(
        self,
        run_dir: Any,
        logging_config: Any,
        *,
        is_rank_zero: bool = True,
        start_iteration: int = 0,
    ) -> Any:
        """Open the run's TensorBoard writer as a registered sink and return it."""

    @abstractmethod
    def sink_records(self) -> list[dict[str, Any]]:
        """Every registered sink as ``{name, enabled, path}``, for provenance."""

    @abstractmethod
    def log_info(
        self,
        message: str,
        model_type: str = "",
        epoch: int = -1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log an info message."""

    @abstractmethod
    def log_warning(
        self,
        message: str,
        model_type: str = "",
        epoch: int = -1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log a warning message."""

    @abstractmethod
    def log_error(
        self,
        message: str,
        model_type: str = "",
        epoch: int = -1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log an error message."""

    @abstractmethod
    def log_critical(
        self,
        message: str,
        model_type: str = "",
        epoch: int = -1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log a critical message: a condition that stops the run.

        Abstract rather than a default shim because an implementation that silently
        lacked this rung is exactly how the training loop's divergence tripwire spent
        its life raising ``AttributeError`` instead of halting (#2254).
        """

    @abstractmethod
    def log_debug(
        self,
        message: str,
        model_type: str = "",
        epoch: int = -1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log a debug message."""

    @abstractmethod
    def log_images(
        self,
        tag: str,
        images: torch.Tensor,
        step: int,
        **kwargs: Any,
    ) -> None:
        """Log a single batch of images with a tag."""

    @abstractmethod
    def log_images_batch(
        self,
        images: torch.Tensor | dict[str, Any],
        step: int,
        prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Log a batch of images."""

    @abstractmethod
    def set_step(self, step: int) -> None:
        """Set the current global step."""

    @abstractmethod
    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch."""

    @property
    @abstractmethod
    def step(self) -> int:
        """Return the current global step."""

    @property
    @abstractmethod
    def epoch(self) -> int:
        """Return the current epoch."""


class IDeviceManager(ABC):
    """Interface for device management.

    ### Device Management
    ```mermaid
    classDiagram
        class IDeviceManager {
            <<interface>>
            +get_device() torch.device
            +move_to_device(data)
            +is_cuda_available() bool
        }
    ```
    """

    @abstractmethod
    def get_device(self) -> torch.device:
        """Get the current device."""

    @abstractmethod
    def move_to_device(self, data: torch.Tensor | TensorDict) -> torch.Tensor | TensorDict:
        """Move data to the current device."""

    @abstractmethod
    def is_cuda_available(self) -> bool:
        """Check if CUDA is available."""


# Alias for backward compatibility
IDeviceService = IDeviceManager


class IMetricsService(ABC):
    """Interface for metrics collection and reporting."""

    @abstractmethod
    def update_metrics(self, metrics: dict[str, float]) -> None:
        """Update current metrics."""

    @abstractmethod
    def get_current_metrics(self) -> dict[str, float]:
        """Get current metrics."""

    @abstractmethod
    def reset_metrics(self) -> None:
        """Reset metrics."""

    @abstractmethod
    def log_metrics(self, step: int) -> None:
        """Log metrics at a specific step."""
