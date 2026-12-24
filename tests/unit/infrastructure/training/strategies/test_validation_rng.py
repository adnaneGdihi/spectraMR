"""``fixed_validation_draws`` pins global-RNG draws and restores the caller's stream."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws


def test_fixed_validation_draws_repeat_and_leave_the_caller_stream_alone():
    torch.manual_seed(7)
    expected_next = torch.rand(3)
    torch.manual_seed(7)
    draws = []
    for _ in range(2):
        with fixed_validation_draws(torch.zeros(1).device, 5):
            draws.append(torch.rand(3))
    assert torch.equal(draws[0], draws[1])
    assert torch.equal(torch.rand(3), expected_next)


def test_draws_differ_between_batch_indices():
    with fixed_validation_draws(torch.device("cpu"), 0):
        first = torch.rand(3)
    with fixed_validation_draws(torch.device("cpu"), 1):
        second = torch.rand(3)
    assert not torch.equal(first, second)


def test_python_random_is_pinned_and_restored_too():
    import random

    random.seed(3)
    expected_next = random.random()
    random.seed(3)
    draws = []
    for _ in range(2):
        with fixed_validation_draws(torch.device("cpu"), 2):
            draws.append(random.getrandbits(31))
    assert draws[0] == draws[1] and random.random() == expected_next
