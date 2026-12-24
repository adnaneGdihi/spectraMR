"""Data loading builders - enforce builder pattern for all dataset creation.

This module provides builders for:
- Datasets (FastMRI, ULF, Paired)
- Collate Strategies (robust, graph, physics)
- Validation and error handling

Key principle: No fallback datasets, no mock data. Real data or fail immediately.
"""

from spectramr.data.collation.strategies import (
    CollateStrategy,
    CollateStrategyFactory,
    GraphCollateStrategy,
    PhysicsCollateStrategy,
    RobustCollateStrategy,
)

from .exceptions import (
    DatasetNotFoundError,
    DatasetTypeNotSupportedError,
    DatasetValidationError,
)

__all__ = [
    "CollateStrategy",
    "CollateStrategyFactory",
    "DatasetNotFoundError",
    "DatasetTypeNotSupportedError",
    "DatasetValidationError",
    "GraphCollateStrategy",
    "PhysicsCollateStrategy",
    "RobustCollateStrategy",
]
