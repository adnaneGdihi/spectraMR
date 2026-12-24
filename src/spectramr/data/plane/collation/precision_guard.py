"""The batch-exit precision check of ``data/collation/precision_guard.py`` on
``native.collate_check_precision`` (``PrecisionPlan::check``). It reads dtypes only; the
narrowing and the float16 pairs of ``half`` mode are made per item before collation.
Equivalence: the owner's pass or raise and message. Peak memory: none.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from spectramr.data.batch_fields import batch_tensor
from spectramr.data.plane._native import native
from spectramr.data.precision import PrecisionPlan, active_precision

CHECKED_KEYS = tuple(native.COLLATE_CHECKED_KEYS)


def check_batch_precision(batch: Any, plan: PrecisionPlan) -> None:
    """Raise when an image or k-space tensor of ``batch`` is not in ``plan``'s dtype."""
    if plan.mode == "header" or batch is None:
        return
    entries = []
    for key in CHECKED_KEYS:
        tensor = batch_tensor(batch, key)
        if tensor is not None:
            entries.append((key, str(tensor.dtype)))
    native.collate_check_precision(plan.mode, entries, str(plan.compute))


@dataclass(frozen=True)
class PrecisionGuardedCollate:
    """``collate`` followed by :func:`check_batch_precision`, behind the link watch
    (``native.plane_check_links``); picklable for spawned workers."""

    collate: Callable[[list[Any]], Any]
    plan: PrecisionPlan

    @property
    def __self__(self) -> Any:
        """The collate's strategy, which the batch-layout check reads through the loader."""
        return getattr(self.collate, "__self__", None)

    @property
    def layout(self) -> Callable[[list[Any]], dict[str, Any]]:
        """The strategy's ``layout``: a pinned pass then collates into its slab. AttributeError
        without one, so the pass falls back to pinning the finished batch."""
        return self.__self__.layout

    def __call__(self, samples: list[Any], out: dict[str, Any] | None = None) -> Any:
        # The director's one collate entry, so the in-place-write watch on links runs here too.
        native.plane_check_links(list(samples))
        batch = self.collate(samples, out) if out else self.collate(samples)
        check_batch_precision(batch, self.plan)
        return batch


def guard_collate(collate: Callable[[list[Any]], Any]) -> PrecisionGuardedCollate:
    """Wrap ``collate`` with the check against the plan this process was configured with."""
    if isinstance(collate, PrecisionGuardedCollate):
        return collate
    return PrecisionGuardedCollate(collate, active_precision())


__all__ = ["CHECKED_KEYS", "PrecisionGuardedCollate", "check_batch_precision", "guard_collate"]
