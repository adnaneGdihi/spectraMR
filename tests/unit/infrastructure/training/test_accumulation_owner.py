"""``executor_accumulation``: who owns gradient accumulation, and whether the loss is divided."""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spectramr.infrastructure.distributed.deepspeed_backend.runtime import DeepSpeedStepPolicy
from spectramr.infrastructure.training.accumulation_owner import (
    AccumulationPlan,
    executor_accumulation,
    is_accumulation_boundary,
    policy_owns_accumulation,
    starts_accumulation_window,
)


def test_an_engine_owned_policy_runs_one_undivided_step() -> None:
    assert executor_accumulation(8, DeepSpeedStepPolicy) == AccumulationPlan(1, False)


@pytest.mark.parametrize(
    ("requested", "plan"), [(-3, (1, False)), (0, (1, False)), (1, (1, False)), (4, (4, True))]
)
def test_the_executor_divides_by_its_declared_count(requested, plan) -> None:
    assert executor_accumulation(requested, SimpleNamespace()) == plan


def test_the_literal_false_keeps_accumulation_in_the_executor() -> None:
    policy = SimpleNamespace(owns_gradient_accumulation=False)
    assert policy_owns_accumulation(policy) is False
    assert executor_accumulation(4, policy) == (4, True)


@pytest.mark.parametrize("flag", [1, 0, "yes", None, MagicMock()])
def test_a_non_bool_flag_is_refused_naming_the_value(flag) -> None:
    policy = SimpleNamespace(owns_gradient_accumulation=flag)
    with pytest.raises(TypeError, match=re.escape(repr(flag))):
        policy_owns_accumulation(policy)
    with pytest.raises(TypeError, match="must be True or False"):
        executor_accumulation(4, policy)


@pytest.mark.parametrize("gas", [1, 2, 4])
@pytest.mark.parametrize("start", [0, 1, 3, 8])
def test_windows_are_gas_micro_batches_and_align_to_multiples_of_gas(gas, start) -> None:
    its = range(start + 1, start + 13)
    steps = [i for i in its if is_accumulation_boundary(i, gas)]
    zeros = [i for i in its if starts_accumulation_window(i, gas)]
    assert steps == [i for i in its if i % gas == 0]
    assert zeros == [i for i in its if i % gas == 1 % gas]
    # Every full window (zeroed at z, stepped at z + gas - 1) holds exactly gas micro-batches.
    for z in zeros:
        if z + gas - 1 in steps:
            assert sum(z <= i <= z + gas - 1 for i in its) == gas


def test_first_window_from_iteration_one_has_gas_micro_batches() -> None:
    gas = 4
    assert [i for i in range(1, 13) if is_accumulation_boundary(i, gas)] == [4, 8, 12]
    assert [i for i in range(1, 13) if starts_accumulation_window(i, gas)] == [1, 5, 9]


@pytest.mark.parametrize("gas", [0, -3])
def test_a_non_positive_count_is_one(gas) -> None:
    assert is_accumulation_boundary(5, gas) and starts_accumulation_window(5, gas)
