"""``PhysicsCollateStrategy``: the owner's dict / tuple / tensor dispatch, each tensor field on
``native.collate_physics_column`` (stack, else pad one axis at its end with a mask).
Equivalence: bitwise with the owner. Peak memory: the batch.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.collation.default import default_collate


def _slots(out: dict[str, torch.Tensor] | None, key: str) -> dict[str, torch.Tensor] | None:
    if not out:
        return None
    slots = {"value": out[key]} if key in out else {}
    if f"{key}_mask" in out:
        slots["mask"] = out[f"{key}_mask"]
    return slots or None


class PhysicsCollateStrategy:
    """``data/collation/strategies.py::PhysicsCollateStrategy``."""

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads

    def _column(self, values: list[torch.Tensor], with_mask: bool, slots=None):
        return native.collate_physics_column(values, with_mask, slots, self.threads)

    def collate(self, batch: list[Any], out: dict[str, torch.Tensor] | None = None) -> Any:
        if not batch:
            return None
        clean = [b for b in batch if b is not None]
        if not clean:
            return None
        elem = clean[0]
        if isinstance(elem, dict):
            return self._collate_dict(clean, out)
        if isinstance(elem, tuple):
            return self._collate_tuple(clean)
        if isinstance(elem, torch.Tensor):
            return self._column(clean, False)[0]
        return default_collate(clean)

    def _collate_dict(self, batch: list[dict], out: dict[str, torch.Tensor] | None) -> dict:
        result: dict[str, Any] = {}
        written: set[str] = set()
        for key in batch[0]:
            values = [b[key] for b in batch if key in b]
            if not values:
                continue
            first = values[0]
            if isinstance(first, tuple):
                result[key] = tuple(self.collate([v[i] for v in values]) for i in range(len(first)))
            elif isinstance(first, torch.Tensor):
                slots = _slots(out, key)
                result[key], mask = self._column(values, True, slots)
                written.update(k for k in (key, f"{key}_mask") if out and k in out)
                if mask is not None:
                    result[f"{key}_mask"] = mask
            else:
                result[key] = values
        if out and set(out) - written:
            raise ValueError(
                f"out names {sorted(set(out) - written)}, which this batch does not write"
            )
        return result

    def _collate_tuple(self, batch: list[tuple]) -> tuple:
        result = []
        for i in range(len(batch[0])):
            elements = [b[i] for b in batch]
            if isinstance(elements[0], torch.Tensor):
                result.append(self._column(elements, False)[0])
            else:
                result.append(elements)
        return tuple(result)


__all__ = ["PhysicsCollateStrategy"]
