"""The device chain's data checks and counts, agreed by every rank."""

from __future__ import annotations

from typing import Any

import torch.distributed as dist

from spectramr.data.plane.device_checks import settle

__all__ = ["chain_record", "settle_on_every_rank"]


def _gathered(value: Any) -> list[Any]:
    """``value`` of every rank, in rank order; a collective when there is more than one."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return [value]
    values: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def settle_on_every_rank() -> None:
    """Wait for the checks of every batch handed over, and raise on every rank when one failed.

    Called before a save, where every rank arrives: only the writing rank reaches the save itself,
    and a batch only a peer saw has trained the same weights.
    """
    failure: ValueError | None = None
    try:
        settle(block=True)
    except ValueError as exc:
        failure = exc
    texts = _gathered(None if failure is None else str(failure))
    if failure is not None:
        raise failure
    for rank, text in enumerate(texts):
        if text is not None:
            raise ValueError(f"rank {rank}: {text}")


def chain_record(pipeline: Any) -> dict[str, Any] | None:
    """``data_split.plane.chain`` as it stands now, ``host_batches`` summed over the ranks; None
    when the run's loaders recorded no chain. A collective."""
    plane = getattr(getattr(pipeline, "data_split", None), "plane", None) or {}
    ranks = [r for r in _gathered(plane.get("chain")) if r]
    if not ranks:
        return None
    out = {role: dict(stamp) for role, stamp in ranks[0].items()}
    for role, stamp in out.items():
        shares = [r[role] for r in ranks if "host_batches" in r.get(role, {})]
        if not shares:
            continue
        stamp["host_batches"] = sum(s["host_batches"] for s in shares)
        reasons = [s["host_batch_reason"] for s in shares if "host_batch_reason" in s]
        if reasons:
            stamp["host_batch_reason"] = reasons[0]
    return out
