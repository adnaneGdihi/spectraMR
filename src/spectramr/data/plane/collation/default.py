"""``RobustCollateStrategy`` and ``FlowCollateStrategy``: torch's ``default_collate`` walk with
its tensor leaf on the Rust stack (``native.plane_stack``), so the structure rules are torch's
own and only the bytes move in Rust. Items already on a device are stacked there. Items of
different dtypes are refused (torch promotes).
Equivalence: bitwise with the owners. Peak memory: the batch.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, MutableMapping
from typing import Any

import torch
from torch.utils.data._utils.collate import collate as _walk
from torch.utils.data._utils.collate import default_collate_fn_map

from spectramr.data.plane._native import native


def _stack(batch: Any, *, collate_fn_map: Any = None) -> torch.Tensor:
    if batch[0].device.type != "cpu":
        # Items a dataset computed on the device; the Rust stack reads CPU memory only.
        if len({(t.device, t.dtype) for t in batch}) > 1:
            raise ValueError("batch items differ in device or dtype")
        return torch.stack(list(batch))
    return native.plane_stack(list(batch))


_FN_MAP = {**default_collate_fn_map, torch.Tensor: _stack}


def _mapping_into(batch: list[Mapping], out: dict[str, torch.Tensor]) -> Any:
    elem = batch[0]
    unknown = set(out) - set(elem)
    if unknown:
        raise ValueError(f"out names {sorted(unknown)}, which this batch does not carry")
    values = {
        key: native.collate_stack_into([d[key] for d in batch], out[key])
        if key in out
        else _walk([d[key] for d in batch], collate_fn_map=_FN_MAP)
        for key in elem
    }
    try:
        if isinstance(elem, MutableMapping):
            clone = copy.copy(elem)
            clone.update(values)
            return clone
        return type(elem)(values)
    except TypeError:
        return values


def default_collate(batch: list[Any], out: dict[str, torch.Tensor] | None = None) -> Any:
    """``torch.utils.data.default_collate``; ``out`` fills top-level keys of a mapping batch."""
    if out:
        if not isinstance(batch[0], Mapping):
            raise TypeError("out is taken only for a batch of mappings")
        return _mapping_into(batch, out)
    return _walk(batch, collate_fn_map=_FN_MAP)


def _unwrap(item: Any) -> Any:
    from spectramr.data.batch_types import TrainingBatch

    if isinstance(item, TrainingBatch):
        d = {"input": item.input, "target": item.target, "metadata": item.metadata}
        if item.mask is not None:
            d["mask"] = item.mask
        item = d
    return {
        k: v.data if hasattr(v, "data") and hasattr(v, "affine") else v for k, v in item.items()
    }


class RobustCollateStrategy:
    """``data/collation/strategies.py::RobustCollateStrategy``."""

    def collate(self, batch: list[Any], out: dict[str, torch.Tensor] | None = None) -> Any:
        clean = [b for b in batch if b is not None]
        if not clean:
            return None
        first = clean[0]
        if isinstance(first, dict) or hasattr(first, "keys"):
            clean = [_unwrap(item) for item in clean]
        elif hasattr(first, "data") and hasattr(first, "affine"):
            clean = [item.data for item in clean]
        return default_collate(clean, out)


class FlowCollateStrategy:
    """``data/collation/strategies.py::FlowCollateStrategy``: strict keys, then the default walk."""

    def collate(self, batch: list[dict[str, Any]], out: dict[str, Any] | None = None) -> Any:
        if not batch:
            raise ValueError("Empty batch")
        keys = set(batch[0])
        for item in batch[1:]:
            if set(item) != keys:
                raise ValueError(
                    f"flow items disagree on keys: {sorted(keys ^ set(item))} present in only some"
                )
        return default_collate(batch, out)


__all__ = ["FlowCollateStrategy", "RobustCollateStrategy", "default_collate"]
