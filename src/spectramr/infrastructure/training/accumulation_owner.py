"""Who owns gradient accumulation: the step executor or the engine behind its step policy.

An engine-owned backend (DeepSpeed) divides the loss and decides accumulation boundaries
inside its own backward and step. If the executor did so as well, the run would get 1/N^2
loss scaling and one real optimizer step per N^2 micro-batches. A policy declares
``owns_gradient_accumulation`` as the literal ``True`` or ``False``, or not at all (the
executor owns it). Any other value (a MagicMock attribute, a stray truthy object) raises
rather than being read as either answer (owner ruling 2026-12-07; non-negotiable 3).

Proved as the Bend law set ``verification/bend/wire/accumulation_owner``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

__all__ = [
    "AccumulationPlan",
    "executor_accumulation",
    "is_accumulation_boundary",
    "policy_owns_accumulation",
    "starts_accumulation_window",
]


class AccumulationPlan(NamedTuple):
    """The executor's micro-batches per optimizer step, and whether it divides each loss."""

    steps: int
    divides_loss: bool


def policy_owns_accumulation(policy: Any) -> bool:
    """Whether *policy* declares, with the literal ``True``, that its engine accumulates.

    Raises:
        TypeError: ``owns_gradient_accumulation`` is present but not a ``bool``.
    """
    flag = getattr(policy, "owns_gradient_accumulation", False)
    if flag is True or flag is False:
        return flag
    raise TypeError(
        f"{type(policy).__name__}.owns_gradient_accumulation must be True or False, "
        f"got {flag!r} ({type(flag).__name__})"
    )


def executor_accumulation(requested: int, policy: Any) -> AccumulationPlan:
    """The executor's accumulation under *policy* for a declared count of *requested*."""
    steps = 1 if policy_owns_accumulation(policy) else max(1, requested)
    return AccumulationPlan(steps, steps > 1)


def is_accumulation_boundary(iteration: int, gas: int) -> bool:
    """Whether the 1-based *iteration* is the last micro-batch of its window, so the optimizer steps."""
    return iteration % max(1, gas) == 0


def starts_accumulation_window(iteration: int, gas: int) -> bool:
    """Whether the 1-based *iteration* is the first micro-batch of its window, so grads are zeroed."""
    return (iteration - 1) % max(1, gas) == 0
