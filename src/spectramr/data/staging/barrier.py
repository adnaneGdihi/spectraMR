"""Rank rendezvous after staging, on a gloo group whose timeout is ``barrier_timeout_s``.

Copy time is unbounded, so it must not count against the NCCL step timeout. The group is
opened before the data build, not after: ``new_group`` is itself a collective, and opening it
after a build whose duration differs per rank would make the rendezvous the slow one.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import torch.distributed as dist

logger = logging.getLogger(__name__)


def open_staging_group(cfg: Any) -> Any | None:
    """A gloo group for :func:`barrier_after_staging`, or ``None`` when no barrier is needed.

    ``None`` when ``mode`` is off, when torch.distributed is not initialised, or when there
    is a single rank. Every rank must call this with the same config.
    """
    if cfg.mode == "off":
        return None
    if not (dist.is_available() and dist.is_initialized()):
        logger.debug("[STAGING] torch.distributed not initialised: no rank barrier")
        return None
    if dist.get_world_size() < 2:
        return None
    return dist.new_group(backend="gloo", timeout=timedelta(seconds=cfg.barrier_timeout_s))


def barrier_after_staging(cfg: Any, group: Any | None) -> None:
    """Block until every rank has finished its data build, then release the group."""
    if cfg.mode == "off" or group is None:
        return
    logger.info("[STAGING] barrier: waiting for all ranks (timeout %ss)", cfg.barrier_timeout_s)
    dist.barrier(group=group)
    dist.destroy_process_group(group)
