"""The batch-level device hook: held float16 data back to compute, after the host-to-device copy.

Under ``data.precision.mode='half'`` the loader chain holds real payloads as float16 and complex
payloads as float16 channel-stacked pairs (re, im adjacent per channel; ``data/volume_types.py``),
and names the paired keys in :data:`PAIR_MARKER` at its exit. :func:`lift_on_device` runs in the
training step and validation staging once the feed (``device_feed.open_feed``) has put the batch on
the device: it rebuilds complex from the named keys and lifts every other float16 tensor to the
compute dtype. It is the only owner of that lift; routes that skip it call
:func:`spectramr.data.precision.require_device_lift_route`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.precision import PrecisionPlan, active_precision
from spectramr.data.volume_types import channel_stacked_to_complex, complex_to_channel_stacked

_LIFTING_MODES = ("half", "header")
_HELD_NARROW = (torch.float16, torch.bfloat16)
_FIELDS = ("input", "target", "mask", "coil_maps")


def hold_as_pair(x: torch.Tensor) -> torch.Tensor:
    """An item ``(C, *S)`` complex as the ``(2C, *S)`` float16 pair the loader holds."""
    if x.ndim < 2:
        raise ValueError(f"a held pair needs (C, *spatial), got {tuple(x.shape)}")
    flat = x.reshape(x.shape[0], -1, x.shape[-1])
    return complex_to_channel_stacked(flat).to(torch.float16).reshape(2 * x.shape[0], *x.shape[1:])


def rebuild_from_pair(x: torch.Tensor, compute: torch.dtype) -> torch.Tensor:
    """A batch ``(B, 2C, *S)`` float16 pair as complex at ``compute``; channel axis 1."""
    if x.dtype != torch.float16 or x.ndim < 3:
        raise TypeError(
            f"a held pair is a float16 (B, 2C, *spatial) tensor, got {x.dtype} {tuple(x.shape)}"
        )
    flat = x.reshape(x.shape[0], x.shape[1], -1, x.shape[-1]).to(compute)
    z = channel_stacked_to_complex(flat)
    return z.reshape(x.shape[0], x.shape[1] // 2, *x.shape[2:])


def _paired_keys(marker: Any) -> frozenset[str] | None:
    if marker is None:
        return None
    items = [marker] if isinstance(marker, str) else list(marker)
    sets = {frozenset(k for k in str(m).split(",") if k) for m in items}
    if len(sets) != 1:
        raise ValueError(
            f"{PAIR_MARKER}: the items of one batch disagree about their paired keys {sets}"
        )
    return sets.pop()


def _lift_nested(value: Any, compute: torch.dtype) -> Any:
    # Recurses where the batch nests: variable-shape lists and torchio {"data": ...} dicts.
    if isinstance(value, torch.Tensor):
        return value.to(compute) if value.dtype in _HELD_NARROW else value
    if isinstance(value, dict):
        return {k: _lift_nested(v, compute) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_lift_nested(v, compute) for v in value)
    return value


def _has_narrow(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.dtype in _HELD_NARROW
    if isinstance(value, dict):
        return any(_has_narrow(v) for v in value.values())
    return isinstance(value, (list, tuple)) and any(_has_narrow(v) for v in value)


def _rebuild(key: str, value: Any, compute: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor):
        return rebuild_from_pair(value, compute)
    if isinstance(value, dict) and isinstance(value.get("data"), torch.Tensor):
        return {**value, "data": rebuild_from_pair(value["data"], compute)}
    if isinstance(value, list) and all(isinstance(v, torch.Tensor) for v in value):
        return [rebuild_from_pair(v.unsqueeze(0), compute)[0] for v in value]
    raise TypeError(
        f"batch[{key!r}] is held as a float16 pair but arrived as {type(value).__name__}"
    )


def _lift(key: str, value: Any, paired: frozenset[str], plan: PrecisionPlan) -> Any:
    if key in paired:
        return _rebuild(key, value, plan.compute)
    if plan.mode == "half" and key in plan.served_complex and _has_narrow(value):
        raise TypeError(
            f"batch[{key!r}] is float16 where complex k-space is served, and no {PAIR_MARKER!r} "
            "names it: a step after the loader chain dropped the marker, so the pair cannot be "
            "told from a real image. Carry the key through, or use data.precision.mode='single'."
        )
    return _lift_nested(value, plan.compute)


def lift_on_device(batch: Any) -> Any:
    """``batch`` (a ``TrainingBatch`` already on its device) with its held data at compute.

    Returns ``batch`` itself, untouched, unless the plan holds data narrower than compute.
    """
    plan = active_precision()
    if plan.mode not in _LIFTING_MODES:
        return batch
    paired = _paired_keys(batch.metadata.get(PAIR_MARKER)) or frozenset()
    present = set(_FIELDS) | set(batch.metadata)
    if paired - present:
        raise KeyError(
            f"{PAIR_MARKER} names {sorted(paired - present)}, which the batch does not carry"
        )
    fields = {name: _lift(name, getattr(batch, name), paired, plan) for name in _FIELDS}
    metadata = {k: _lift(k, v, paired, plan) for k, v in batch.metadata.items() if k != PAIR_MARKER}
    return dataclasses.replace(batch, **fields, metadata=metadata)


__all__ = ["PAIR_MARKER", "hold_as_pair", "lift_on_device", "rebuild_from_pair"]
