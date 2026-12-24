"""The classical k-space strategy declares that it steps nothing, and refuses a network."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn

from spectramr.core.parameter_free import require_parameter_free_run, strategy_builds_no_optimizer
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.classical_kspace_recon_strategy import (
    ClassicalKSpaceReconStrategy,
)
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy


class _Solved(nn.Module):
    classical_solver = object()


class _Network(nn.Module):
    classical_solver = None

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 2)


def _setup(generator: nn.Module) -> None:
    strategy = MagicMock(spec=ClassicalKSpaceReconStrategy)
    strategy.env = SimpleNamespace(generator=generator)
    with patch.object(DiffusionTrainingStrategy, "_setup_strategy_specific_components"):
        ClassicalKSpaceReconStrategy._setup_strategy_specific_components(strategy)


def test_it_builds_no_optimizer_and_the_diffusion_strategy_does_not() -> None:
    assert strategy_builds_no_optimizer(ClassicalKSpaceReconStrategy)
    assert not strategy_builds_no_optimizer(DiffusionTrainingStrategy)


def test_a_solver_generator_is_accepted_and_a_network_refused() -> None:
    _setup(_Solved())
    with pytest.raises(ConfigurationError, match="network backbone"):
        _setup(_Network())


def test_the_run_guard_wants_validate_only() -> None:
    assert require_parameter_free_run(
        _Solved(), validate_only=True, resume=None, builds_no_optimizer=True
    )
    with pytest.raises(ValueError, match="validate-only"):
        require_parameter_free_run(
            _Solved(), validate_only=False, resume=None, builds_no_optimizer=True
        )
    # A network under this strategy would never be stepped: refused.
    with pytest.raises(ValueError, match="trainable"):
        require_parameter_free_run(
            _Network(), validate_only=True, resume=None, builds_no_optimizer=True
        )
