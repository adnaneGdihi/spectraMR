"""Unit tests for training orchestration services."""


class TestPipelineExecutionService:
    """Test pipeline execution service."""

    def test_service_exists(self):
        """Test pipeline execution service exists."""
        from spectramr.infrastructure.services.pipeline_execution_service import (
            PipelineExecutionService,
        )

        assert hasattr(PipelineExecutionService, "__init__")


# TestValidationService removed with the module (#710). Its single assertion was
# `hasattr(ValidationService, "__init__")` -- true of every class in Python, so it
# passed regardless of whether the service worked. The service itself fabricated
# its result: `run_validation` hardcoded `validation_loss: 0.0` and
# `get_best_validation_result` then sorted by that constant.
