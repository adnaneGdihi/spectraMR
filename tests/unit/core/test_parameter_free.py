"""The parameter-free declaration: one owner, and both disagreements raise."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from spectramr.core.parameter_free import (
    class_is_parameter_free,
    declares_parameter_free,
    require_no_optimizer_model,
    require_parameter_free_run,
    strategy_builds_no_optimizer,
)


class _Solver(nn.Module):
    parameter_free = True


class _SolverWithWeights(nn.Module):
    parameter_free = True

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 2, 1)


class _NetworkThatLostItsLayers(nn.Module):
    """Zero parameters, no declaration: what a failed layer registration looks like."""


def test_declared_solver_is_parameter_free_and_a_network_is_not() -> None:
    assert declares_parameter_free(_Solver())
    assert not declares_parameter_free(nn.Conv2d(2, 2, 1))
    assert not declares_parameter_free(object())


def test_declared_model_holding_parameters_raises() -> None:
    with pytest.raises(ValueError, match="declares parameter_free but holds 6 parameters"):
        declares_parameter_free(_SolverWithWeights())


def test_zero_parameters_without_the_declaration_raises() -> None:
    """Never inferred from the count: an empty network must not be graded weightless."""
    with pytest.raises(ValueError, match="does not declare parameter_free"):
        declares_parameter_free(_NetworkThatLostItsLayers())


def test_run_guard_admits_only_validate_only_without_resume() -> None:
    assert require_parameter_free_run(_Solver(), validate_only=True, resume=None)
    assert not require_parameter_free_run(nn.Linear(2, 2), validate_only=False, resume="auto")
    assert not require_parameter_free_run(None, validate_only=False, resume=None)
    with pytest.raises(ValueError, match="nothing to train"):
        require_parameter_free_run(_Solver(), validate_only=False, resume=None)
    with pytest.raises(ValueError, match="no checkpoint to resume"):
        require_parameter_free_run(_Solver(), validate_only=True, resume="auto")


def test_a_mock_or_an_instance_attribute_is_not_a_declaration() -> None:
    """A MagicMock answers every attribute truthily; only the class's literal True counts."""
    from unittest.mock import MagicMock

    assert not declares_parameter_free(MagicMock())
    assert not require_parameter_free_run(MagicMock(), validate_only=False, resume=None)
    network = nn.Linear(2, 2)
    network.parameter_free = True  # type: ignore[attr-defined]
    assert not declares_parameter_free(network)


def _fitted_operator() -> nn.Module:
    """A hardware-warp operator after its fit: non-empty but frozen coefficients."""
    from spectramr.models.generators.hardware_warp_operator import HardwareWarpOperator

    op = HardwareWarpOperator(in_channels=1, out_channels=1)
    op.coeffs.data = torch.zeros(5, dtype=torch.float64)
    return op


def test_fitted_operator_is_refused_training_under_no_optimizer_strategy() -> None:
    op = _fitted_operator()
    assert require_parameter_free_run(
        op, validate_only=True, resume=None, builds_no_optimizer=True
    ) is True
    with pytest.raises(ValueError, match="nothing to train"):
        require_parameter_free_run(op, validate_only=False, resume=None, builds_no_optimizer=True)


def test_fitted_operator_without_the_strategy_declaration_is_not_parameter_free() -> None:
    op = _fitted_operator()
    assert declares_parameter_free(op) is False
    assert require_parameter_free_run(op, validate_only=False, resume=None) is False


def test_no_optimizer_strategy_with_a_trainable_model_raises() -> None:
    with pytest.raises(ValueError, match="trainable"):
        require_no_optimizer_model(nn.Linear(2, 2))


def test_calibration_strategy_declares_no_optimizer() -> None:
    from spectramr.infrastructure.training.strategies.hardware_warp_calibration_strategy import (
        HardwareWarpCalibrationStrategy,
    )

    assert strategy_builds_no_optimizer(HardwareWarpCalibrationStrategy) is True
    assert strategy_builds_no_optimizer(nn.Module) is False


class _Wrapper(nn.Module):
    """A generator that hosts either a solver or a network in its backbone seat."""

    parameter_free_via = "_solver"

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.seat = inner
        self._solver = inner if getattr(type(inner), "parameter_free", False) else None


def test_a_wrapper_is_parameter_free_through_its_named_solver() -> None:
    assert declares_parameter_free(_Wrapper(_Solver()))
    assert not declares_parameter_free(_Wrapper(nn.Conv2d(2, 2, 1)))


def test_a_wrapper_around_a_solver_that_holds_weights_still_raises() -> None:
    with pytest.raises(ValueError, match="declares parameter_free but holds 6 parameters"):
        declares_parameter_free(_Wrapper(_SolverWithWeights()))


def test_a_network_emptied_by_zero3_is_not_parameter_free() -> None:
    """ZeRO-3 leaves an empty tensor between steps and records the size in ``ds_numel``."""
    net = nn.Linear(4, 2)
    for p in net.parameters():
        cast(Any, p).ds_numel = p.numel()
        p.data = torch.empty(0)
    assert declares_parameter_free(net) is False


def test_the_class_answers_before_a_model_is_built() -> None:
    assert class_is_parameter_free(_Solver)
    assert not class_is_parameter_free(nn.Conv2d) and not class_is_parameter_free(None)
