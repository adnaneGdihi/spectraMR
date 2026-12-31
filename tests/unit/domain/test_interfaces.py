"""Comprehensive unit tests for interface definitions.

Tests cover:
- Service interfaces: ILoggingService, IDeviceService, ICheckpointService, etc.
- Dataset interfaces: IDataLoader, IImageTransformer, IAugmentationStrategy, etc.
- Protocol compliance and abstract method definitions
- Interface inheritance and method signatures
"""

import inspect
from abc import ABC
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from spectramr.domain.interfaces.checkpoint_service_interface import ICheckpointService
from spectramr.domain.interfaces.service_interfaces import (
    IDeviceManager,
    ILoggingService,
    IMetricsService,
)


class TestILoggingService:
    """Test ILoggingService interface."""

    def test_is_abstract_class(self):
        """Test that ILoggingService is an abstract class."""
        assert inspect.isabstract(ILoggingService)
        assert issubclass(ILoggingService, ABC)

    def test_abstract_methods(self):
        """Test that all required abstract methods are defined."""
        abstract_methods = ILoggingService.__abstractmethods__

        expected_methods = {
            "setup",
            "get_logger",
            "log_info",
            "log_warning",
            "log_error",
            "log_critical",
            "log_debug",
            "log_images_batch",
            "open_tensorboard",
            "sink_records",
            "epoch",
            "step",
            "set_epoch",
            "set_step",
            "log_images",
        }

        assert abstract_methods == expected_methods

    def test_method_signatures(self):
        """Test method signatures are correct."""
        # Check setup method
        setup_sig = inspect.signature(ILoggingService.setup)
        assert "log_dir" in setup_sig.parameters
        assert "log_level" in setup_sig.parameters
        assert setup_sig.parameters["log_level"].default == "INFO"

        # Check log_info method
        log_info_sig = inspect.signature(ILoggingService.log_info)
        assert "message" in log_info_sig.parameters
        assert "model_type" in log_info_sig.parameters
        assert log_info_sig.parameters["model_type"].default == ""

    def test_can_create_concrete_implementation(self):
        """Test that we can create a concrete implementation."""

        class ConcreteLoggingService(ILoggingService):
            def setup(
                self,
                log_dir: str,
                log_level: str = "INFO",
                config: dict[str, Any] | None = None,
            ) -> None:
                pass

            def open_tensorboard(self, run_dir, logging_config, **kwargs) -> Any:
                return None

            def sink_records(self) -> list[dict[str, Any]]:
                return []

            def get_logger(self, name: str) -> Any:
                return Mock()

            def log_info(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_warning(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_error(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_critical(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_debug(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_images_batch(
                self,
                images: torch.Tensor,
                step: int,
                prefix: str | None = None,
                **kwargs: Any,
            ) -> None:
                pass

            @property
            def epoch(self) -> int:
                return 0

            @property
            def step(self) -> int:
                return 0

            def set_epoch(self, epoch: int) -> None:
                pass

            def set_step(self, step: int) -> None:
                pass

            def log_images(
                self,
                images: Any,
                title: str,
                step: int | None = None,
                **kwargs: Any,
            ) -> None:
                pass

        # Should not raise an exception
        service = ConcreteLoggingService()
        assert isinstance(service, ILoggingService)


class TestIDeviceManager:
    """Test IDeviceManager interface."""

    def test_is_abstract_class(self):
        """Test that IDeviceManager is an abstract class."""
        assert inspect.isabstract(IDeviceManager)
        assert issubclass(IDeviceManager, ABC)

    def test_abstract_methods(self):
        """Test that all required abstract methods are defined."""
        abstract_methods = IDeviceManager.__abstractmethods__

        expected_methods = {
            "get_device",
            "move_to_device",
            "is_cuda_available",
        }

        assert abstract_methods == expected_methods

    def test_can_create_concrete_implementation(self):
        """Test that we can create a concrete implementation."""

        class ConcreteDeviceManager(IDeviceManager):
            def get_device(self) -> torch.device:
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")

            def move_to_device(self, data: Any) -> Any:
                return data

            def is_cuda_available(self) -> bool:
                return False

        service = ConcreteDeviceManager()
        assert isinstance(service, IDeviceManager)


class TestICheckpointService:
    """Test ICheckpointService interface."""

    def test_is_abstract_class(self):
        """Test that ICheckpointService is an abstract class."""
        assert inspect.isabstract(ICheckpointService)
        assert issubclass(ICheckpointService, ABC)

    def test_abstract_methods(self):
        """Test that all required abstract methods are defined."""
        abstract_methods = ICheckpointService.__abstractmethods__

        expected_methods = {"save_step", "save_best", "resume", "best_weights"}

        assert abstract_methods == expected_methods

    def test_method_signatures(self):
        """Test method signatures are correct."""
        save_sig = inspect.signature(ICheckpointService.save_step)
        assert list(save_sig.parameters) == ["self", "pipeline", "kwargs"]

    def test_can_create_concrete_implementation(self):
        """Test that we can create a concrete implementation."""

        class ConcreteCheckpointService(ICheckpointService):
            def save_step(self, pipeline: Any, **kwargs: Any) -> Any:
                pass

            def save_best(self, pipeline: Any, **kwargs: Any) -> Any:
                pass

            def resume(self, path: Any, pipeline: Any, **kwargs: Any) -> Any:
                pass

            def best_weights(self, path: Any, pipeline: Any, **kwargs: Any) -> None:
                pass

        service = ConcreteCheckpointService()
        assert isinstance(service, ICheckpointService)


class TestIMetricsService:
    """Test IMetricsService interface."""

    def test_is_abstract_class(self):
        """Test that IMetricsService is an abstract class."""
        assert inspect.isabstract(IMetricsService)
        assert issubclass(IMetricsService, ABC)

    def test_abstract_methods(self):
        """Test that all required abstract methods are defined."""
        abstract_methods = IMetricsService.__abstractmethods__

        expected_methods = {
            "update_metrics",
            "get_current_metrics",
            "reset_metrics",
            "log_metrics",
        }

        assert abstract_methods == expected_methods

    def test_can_create_concrete_implementation(self):
        """Test that we can create a concrete implementation."""

        class ConcreteMetricsService(IMetricsService):
            def update_metrics(self, metrics: dict[str, Any]) -> None:
                pass

            def get_current_metrics(self) -> dict[str, Any]:
                return {}

            def reset_metrics(self) -> None:
                pass

            def log_metrics(self, step: int) -> None:
                pass

        service = ConcreteMetricsService()
        assert isinstance(service, IMetricsService)


class TestInterfaceInheritance:
    """Test interface inheritance and multiple interface implementation."""

    def test_multiple_interface_inheritance(self):
        """Test that a class can implement multiple interfaces."""

        class MultiInterfaceService(
            ILoggingService,
            IDeviceManager,
            IMetricsService,
        ):
            # ILoggingService methods
            def setup(
                self,
                log_dir: str,
                log_level: str = "INFO",
                config: dict[str, Any] | None = None,
            ) -> None:
                pass

            def open_tensorboard(self, run_dir, logging_config, **kwargs) -> Any:
                return None

            def sink_records(self) -> list[dict[str, Any]]:
                return []

            def get_logger(self, name: str) -> Any:
                return Mock()

            def log_info(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_warning(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_error(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_critical(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_debug(
                self,
                message: str,
                model_type: str = "",
                epoch: int = -1,
                extra: dict[str, Any] | None = None,
            ) -> None:
                pass

            def log_images_batch(
                self,
                images: torch.Tensor,
                step: int,
                prefix: str | None = None,
                **kwargs: Any,
            ) -> None:
                pass

            @property
            def epoch(self) -> int:
                return 0

            @property
            def step(self) -> int:
                return 0

            def set_epoch(self, epoch: int) -> None:
                pass

            def set_step(self, step: int) -> None:
                pass

            def log_images(
                self,
                images: Any,
                title: str,
                step: int | None = None,
                **kwargs: Any,
            ) -> None:
                pass

            # IDeviceManager methods
            def get_device(self) -> torch.device:
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")

            def move_to_device(self, data: Any) -> Any:
                return data

            def is_cuda_available(self) -> bool:
                return False

            # IMetricsService methods
            def update_metrics(self, metrics: dict[str, Any]) -> None:
                pass

            def get_current_metrics(self) -> dict[str, Any]:
                return {}

            def reset_metrics(self) -> None:
                pass

            def log_metrics(self, step: int) -> None:
                pass

        service = MultiInterfaceService()

        # Should be instance of all interfaces
        assert isinstance(service, ILoggingService)
        assert isinstance(service, IDeviceManager)
        assert isinstance(service, IMetricsService)


if __name__ == "__main__":
    pytest.main([__file__])
