"""Training Strategy Mixins.

Provides composable mixin classes for training strategies following
Single Responsibility Principle (SKILL_ARCHITECTURE.md):
- BatchPreparationMixin: Batch unpacking and device transfer
- ValidationMixin: Config validation and error handling
"""

from .batch_preparation import BatchPreparationMixin
from .validation import ValidationMixin

__all__ = [
    "BatchPreparationMixin",
    "ValidationMixin",
]
