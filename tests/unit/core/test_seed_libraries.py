"""``seed_libraries`` seeds NumPy with a bounded value when the master does not fit 32 bits."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.core.seed_libraries import seed_libraries
from spectramr.core.seeding import SeedPlan, derive_seed

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("master", [0, 42, 2**32 - 1])
def test_a_master_below_2_pow_32_seeds_numpy_with_itself(master: int) -> None:
    plan = SeedPlan(master=master)
    assert plan.numpy_seed() == master
    seed_libraries(plan, "init")
    expected = np.random.RandomState(master).rand(2)
    seed_libraries(plan, "init")
    assert np.array_equal(np.random.rand(2), expected)


@pytest.mark.parametrize("master", [2**32, 2**40 + 3, 2**62])
def test_a_master_past_32_bits_does_not_raise_and_stamps_the_numpy_seed(master: int) -> None:
    plan = SeedPlan(master=master, data_rank=1)
    assert seed_libraries(plan, "data") == master + 1
    assert 0 <= plan.numpy_seed() < 2**32 and plan.numpy_seed() != master % 2**32
    assert plan.provenance()["numpy_seed"] == plan.numpy_seed()
    assert torch.initial_seed() == master + 1
    assert derive_seed(master, "mask", ("x",)) >= 0


def test_seed_libraries_reaches_the_accelerator_backend() -> None:
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    fake = FakeCudaBackend()
    previous = replace_backend(fake)
    try:
        seed_libraries(SeedPlan(master=7), "init")
    finally:
        replace_backend(previous)
    assert ("manual_seed_all", (7,)) in fake.calls


@pytest.mark.parametrize(("rank", "phase"), [(0, "init"), (3, "data")])
def test_the_log_phase_defaults_from_the_data_rank(rank: int, phase: str, caplog) -> None:
    with caplog.at_level("INFO", logger="spectramr.core.seed_libraries"):
        seed_libraries(SeedPlan(master=7, data_rank=rank))
    assert f"seed phase={phase}" in caplog.text
