"""The PR-CC science helper, importable without a training environment."""

import pytest

from spectramr.infrastructure.calibration.phys_residual_calibration import (
    _extract_input_target_b0,
)

pytestmark = pytest.mark.unit


def test_batch_extraction_raises_on_unknown_shape() -> None:
    with pytest.raises(ValueError):
        _extract_input_target_b0("not a batch", default_b0=0.3)
