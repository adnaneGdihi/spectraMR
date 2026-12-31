"""Torch steps of a transform chain on a device batch.

Most stages run in ``spectramr_io``. A member with ``apply_device_batch(batch, source)`` is a torch
step instead: the native chain runs the members around it, and each item's draw counter is carried
over the gap, so the draws of later stages are those of the host chain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.data.plane.compose import Compose

__all__ = ["is_torch_step", "run_with_steps"]


def is_torch_step(member: Any) -> bool:
    """Whether ``member`` brings its own batched device form."""
    return hasattr(type(member), "apply_device_batch")


def run_with_steps(
    ext: Any,
    members: Sequence[Any],
    batch: Mapping[str, Any],
    source: Mapping[str, Any],
    key: tuple[int, int, Sequence[Any]],
    on_stage: Any = None,
) -> Any:
    """``ext.run_chain`` over ``members`` with the torch steps among them; ``source`` is the host
    batch that ``batch`` was copied from."""
    root, pass_index, samples = key
    counters: list[int] = [0] * len(samples)
    at = 0
    while at < len(members):
        if is_torch_step(member := members[at]):
            batch = member.apply_device_batch(batch, source)
            if on_stage is not None:
                on_stage(type(member).__name__, batch)
            at += 1
            continue
        end = next((i for i in range(at, len(members)) if is_torch_step(members[i])), len(members))
        scope = ext.PlaneKey(root, pass_index, list(samples), counters)
        batch = ext.run_chain(Compose(members[at:end]), batch, key=scope, on_stage=on_stage)
        counters, at = batch.draws, end
    out = ext.ChainBatch(batch)
    out.draws = counters
    return out
