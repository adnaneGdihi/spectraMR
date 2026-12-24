import pytest
import torch

from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
    require_finite_acquisition,
)


def test_nan_acquisition_vector_raises() -> None:
    require_finite_acquisition(torch.ones(2, 5))
    with pytest.raises(ValueError, match="not finite"):
        require_finite_acquisition(torch.full((2, 5), float("nan")))
