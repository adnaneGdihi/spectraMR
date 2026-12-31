from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class IDevicePolicy(Protocol):
    """Protocol for device usage policies."""

    def get_device(self) -> torch.device:
        """Get the primary computation device."""
        ...

    def move_to_device(self, data: Any) -> Any:
        """Move tensor or collection to the target device."""
        ...


@runtime_checkable
class IExecutionContext(Protocol):
    """Protocol for execution context."""

    execution_id: str
    device: torch.device
    enable_profiling: bool
    metadata: dict[str, Any]


@runtime_checkable
class IExecutionResult(Protocol):
    """Protocol for execution results."""

    execution_id: str
    status: Any
    output_data: Any
    error: Any
    metrics: Any


@runtime_checkable
class IPipelineExecutionService(Protocol):
    """Protocol for pipeline execution service.

    ### Infrastructure Execution Hierarchy
    ```mermaid
    classDiagram
        class IDevicePolicy {
            <<protocol>>
            +get_device()
            +move_to_device(data)
        }
        class IPipelineExecutionService {
            <<protocol>>
            +execute_pipeline(pipeline, data, context)
        }
        class IExecutionContext {
            <<protocol>>
            +str execution_id
            +torch.device device
            +bool enable_profiling
        }
        class IExecutionResult {
            <<protocol>>
            +str execution_id
            +Any status
            +Any output_data
        }
        IPipelineExecutionService ..> IExecutionContext : uses
        IPipelineExecutionService ..> IExecutionResult : returns
    ```
    """

    def execute_pipeline(
        self, pipeline: Any, data: Any, context: IExecutionContext, **kwargs
    ) -> IExecutionResult:
        """Execute a pipeline with monitoring and error handling."""
        ...


@runtime_checkable
class IPhysicsOperator(Protocol):
    """
    Protocol for physics operators (FFT, NUFFT, data consistency).

    All physics operators must implement this interface.
    """

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Apply the physics operator.

        Args:
            x: Input tensor
            **kwargs: Operator-specific parameters (e.g., mask, sensitivity maps)

        Returns:
            Transformed tensor
        """
        ...

    def adjoint(self, y: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Apply the adjoint (inverse) of the physics operator.

        Args:
            y: Input tensor in transformed domain
            **kwargs: Operator-specific parameters

        Returns:
            Tensor in original domain
        """
        ...
