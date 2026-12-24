"""The loader-boundary check that a collated batch carries the HELD precision.

The loader chain computes in the compute precision and narrows back to the held one at its exit
(``data/chain_precision.py``); this is where that is verified.

Every loader the director builds wraps its collate function in :class:`PrecisionGuardedCollate`,
so a transform or collate step that resets the dtype the readers set raises with the batch key
named. The stored dtype is not known here, so each tensor is checked against the plan's target
for its own kind (real against the planned real dtype, complex against the planned complex dtype);
``header`` mode has no single target and is not checked. The check reads ``tensor.dtype`` only:
no host sync, no copy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from spectramr.data.batch_fields import batch_tensor
from spectramr.data.precision import PrecisionPlan, active_precision

# The image and k-space payloads the model consumes; masks, maps and coordinates are not data.
CHECKED_KEYS = ("input", "target", "kspace", "image", "masked_kspace")


def check_batch_precision(batch: Any, plan: PrecisionPlan) -> None:
    """Raise when an image or k-space tensor of ``batch`` is not in ``plan``'s dtype."""
    if plan.mode == "header" or batch is None:
        return
    for key in CHECKED_KEYS:
        tensor = batch_tensor(batch, key)
        if tensor is not None and (tensor.is_floating_point() or tensor.is_complex()):
            plan.check(tensor, tensor.dtype, f"batch[{key!r}]")


@dataclass(frozen=True)
class PrecisionGuardedCollate:
    """``collate`` followed by :func:`check_batch_precision`; picklable for spawned workers."""

    collate: Callable[[list[Any]], Any]
    plan: PrecisionPlan

    def __call__(self, samples: list[Any]) -> Any:
        batch = self.collate(samples)
        check_batch_precision(batch, self.plan)
        return batch


def guard_collate(collate: Callable[[list[Any]], Any]) -> PrecisionGuardedCollate:
    """Wrap ``collate`` with the check against the plan this process was configured with."""
    if isinstance(collate, PrecisionGuardedCollate):
        return collate
    return PrecisionGuardedCollate(collate, active_precision())


__all__ = ["CHECKED_KEYS", "PrecisionGuardedCollate", "check_batch_precision", "guard_collate"]
