"""Strategy Helpers Module

This module contains helper classes for initializing and managing training strategies.
It serves as a shared utility to reduce code duplication across different strategy implementations.
"""

import contextlib
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError


class StrategyInitializationHelper:
    """Helper class for strategy initialization and common tasks."""

    @staticmethod
    def initialize_loss_computer(strategy: Any, loss_computer_cls: type) -> None:
        """Initialize loss computer for the strategy.

        SSOT Principle: Ensure context provides loss_function dict before initializing.
        The losses dict may be provided via:
        - TrainingEnvironment.loss_function property (aliases losses)
        - Direct hasattr check for backward compatibility

        Args:
            strategy: The training strategy instance
            loss_computer_cls: The class of the loss computer to instantiate
        """
        context = getattr(strategy, "env", None) or getattr(strategy, "state", None)
        if context is None:
            raise AttributeError(
                "Strategy must have 'env' or 'state' attribute to initialize loss computer"
            )

        # Verify context has loss_function available (via property or attribute)
        if not hasattr(context, "loss_function"):
            raise AttributeError(
                f"Context must have 'loss_function' accessible. "
                f"Got context type: {type(context).__name__}, "
                f"Available attributes: {[a for a in dir(context) if not a.startswith('_')]}"
            )

        # Instantiate loss computer with strategy context
        strategy.loss_computer = loss_computer_cls(context)

        # Log initialization if logging service available
        if hasattr(strategy, "logging_service"):
            strategy.logging_service.log_info(
                f"Initialized {loss_computer_cls.__name__}",
                model_type=getattr(context, "model_type", "unknown"),
            )

    @staticmethod
    def initialize_profiling_service(strategy: Any, fallback_enabled: bool = False) -> None:
        """Initialize profiling service interactions.

        Args:
            strategy: The training strategy instance
            fallback_enabled: Whether to enable fallback mechanisms
        """
        # Wire to CUDA NVTX profiling if available for nsight/nvprof visibility
        strategy._profiling_enabled = False
        if torch.cuda.is_available():
            strategy._profiling_enabled = True
        if hasattr(strategy, "logging_service"):
            strategy.logging_service.log_info(
                f"Profiling service initialized (NVTX={'enabled' if getattr(strategy, '_profiling_enabled', False) else 'disabled'}, "
                f"fallback={fallback_enabled})",
                model_type=getattr(
                    getattr(strategy, "env", getattr(strategy, "state", None)),
                    "model_type",
                    "unknown",
                ),
            )

    @staticmethod
    @contextlib.contextmanager
    def create_profiling_context(strategy: Any, name: str, **metadata: Any):
        """Create a profiling context for a specific operation.

        Args:
            strategy: The training strategy instance
            name: Name of the operation to profile
            **metadata: Additional metadata for the profile
        """
        # Use CUDA NVTX ranges for GPU profiler integration (nsight, nvprof)
        use_nvtx = torch.cuda.is_available() and getattr(strategy, "_profiling_enabled", False)

        if use_nvtx:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if use_nvtx:
                torch.cuda.nvtx.range_pop()

    @staticmethod
    def initialize_data_consistency(
        strategy: Any,
        use_dc: bool = True,
        dc_weight: float = 1.0,
        dc_method: str = "simple",
    ) -> None:
        """Initialize data consistency layer for physics-aware reconstruction.

        [PHASE 2] This method now prioritizes model-integrated DC layers to
        prevent double application and support learnable parameters (e.g. SoftDC).

        Args:
            strategy: The training strategy instance
            use_dc: Whether to enable data consistency
            dc_weight: Weight for data consistency term (legacy/fallback)
            dc_method: Method identifier (legacy/fallback)
        """
        if not use_dc:
            strategy.dc_layer = None
            strategy.use_dc = False
            return

        # 1. Prioritize model-integrated DC
        # unwrap_model, not one ``.module`` hop: a compiled-then-DDP model nests
        # as DDP(OptimizedModule), and the DC layer sits on the innermost module.
        gen = unwrap_model(getattr(strategy, "generator_model", None))

        if hasattr(gen, "dc_layer") and gen.dc_layer is not None:
            strategy.dc_layer = gen.dc_layer
            strategy.use_dc = True
            if hasattr(strategy, "logging_service"):
                strategy.logging_service.log_info(
                    f"🧲 Strategy DC: Reusing model-integrated {type(strategy.dc_layer).__name__}"
                )
            return

        # 2. DC is model-integrated: the strategy never builds a layer of its own.
        strategy.dc_layer = None
        strategy.use_dc = False
        StrategyInitializationHelper.refuse_unconsumed_data_consistency(strategy, gen)

    @staticmethod
    def data_consistency_consumer(strategy: Any, gen: Any) -> str | None:
        """What applies the declared data consistency for this run, or ``None``.

        A generator consumes it through a ``dc_layer``, a ``*DataConsistency*`` submodule, or by
        recording the forwarded ``use_dc`` / ``dc_method`` kwargs; a strategy consumes it by
        declaring ``applies_data_consistency_itself``.
        """
        if getattr(gen, "dc_layer", None) is not None:
            return f"{type(gen).__name__}.dc_layer"
        if isinstance(gen, torch.nn.Module):
            integrated = sorted(
                {type(m).__name__ for m in gen.modules() if "DataConsistency" in type(m).__name__}
            )
            if integrated:
                # Applied inside the generator's own forward under another attribute name.
                return f"{type(gen).__name__} applies {integrated} internally"
        if any(hasattr(gen, name) for name in ("use_dc", "dc_method")):
            return f"{type(gen).__name__} reads the forwarded DC kwargs"
        applies_itself = getattr(type(strategy), "applies_data_consistency_itself", None)
        if applies_itself is not None and applies_itself(strategy, gen):
            # The strategy runs DC outside the generator (off-grid samples, a posterior sampler).
            return f"{type(strategy).__name__} applies it"
        return None

    @staticmethod
    def refuse_unconsumed_data_consistency(strategy: Any, gen: Any) -> None:
        """Raise when the declared data consistency has no consumer in ``gen`` or ``strategy``.

        One owner for every strategy family: the base constructor calls it for each arm that
        declares ``physics.data_consistency.enabled: true``. A generator that is not a module
        (a test double, a strategy that builds its network later) is not judged.
        """
        if not isinstance(gen, torch.nn.Module):
            return
        consumer = StrategyInitializationHelper.data_consistency_consumer(strategy, gen)
        if consumer is not None:
            if hasattr(strategy, "logging_service"):
                strategy.logging_service.log_info(f"🧲 Strategy DC: {consumer}")
            return
        raise ConfigurationError(
            f"physics.data_consistency.enabled is true, but {type(gen).__name__} builds no "
            f"data-consistency operator and {type(strategy).__name__} applies none, so the run "
            "would train with none. Set physics.data_consistency.enabled: false, or use a "
            "generator that owns a DC layer."
        )

    @staticmethod
    def initialize_metrics_adapter(strategy: Any, adapter_cls: type) -> None:
        """Initialize a metrics adapter for the strategy.

        Args:
            strategy: The training strategy instance
            adapter_cls: The class of the metrics adapter
        """
        try:
            strategy.metrics_adapter = adapter_cls()
        except Exception:
            strategy.metrics_adapter = None
