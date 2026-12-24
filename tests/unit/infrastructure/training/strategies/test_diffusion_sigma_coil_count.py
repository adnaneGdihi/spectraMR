"""Contract I10: the training sigma seat reads the model's declared coils, not the tensor's width.

Under ``noise_sigma_source: whitened`` (the coil_agnostic arms) the sigma owner ignores
the coil count, so a narrower measurement used to pass silently.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

_ARM = "experiments/inprogress/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml"


@pytest.fixture(scope="module")
def host() -> MagicMock:
    root = Path(__file__).resolve().parents[5]
    mock = MagicMock()
    mock.config = TrainingSettings.from_yaml(str(root / _ARM))
    mock.generator_model = SimpleNamespace(out_channels=8)  # the arm's four coils
    return mock


def _sigma(host: MagicMock, measurement: torch.Tensor) -> torch.Tensor | None:
    batch = {"kspace_scale": torch.tensor([2.0, 4.0])}
    return DiffusionTrainingStrategy._measurement_noise_sigma(host, batch, measurement)


def test_the_declared_coils_set_the_noise_level(host) -> None:
    assert host.config.physics.data_consistency.noise_sigma_source == "whitened"
    torch.testing.assert_close(_sigma(host, torch.zeros(2, 8, 4, 4)), torch.tensor([0.5, 0.25]))


def test_planted_three_coil_measurement_on_a_four_coil_model_raises(host) -> None:
    with pytest.raises(ValueError, match="carries 3 coils, but the model declares 4"):
        _sigma(host, torch.zeros(2, 6, 4, 4))
