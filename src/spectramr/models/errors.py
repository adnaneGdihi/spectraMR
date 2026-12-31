"""Model Error Classes
==================

Custom exception and error code classes for model creation and validation.
"""

from enum import Enum


class FallbackCode(Enum):
    """Error codes for model factory fallback scenarios."""

    UNKNOWN_GENERATOR_TYPE = "unknown_generator_type"
    UNKNOWN_DISCRIMINATOR_TYPE = "unknown_discriminator_type"
    PARAMETER_MAPPING_FAILED = "parameter_mapping_failed"
    MODEL_VALIDATION_FAILED = "model_validation_failed"


class ModelCreationError(Exception):
    """Exception raised when model creation fails."""

    def __init__(self, message: str, code: FallbackCode | None = None):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        if self.code:
            return f"{self.code.value}: {self.message}"
        return self.message
