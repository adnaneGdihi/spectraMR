"""Run a module-level function on several CPU processes joined by a gloo group."""

from __future__ import annotations

import datetime
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

__all__ = ["run_ranks"]


def _entry(rank: int, world: int, folder: str, worker: Callable[..., Any], args: tuple) -> None:
    torch.set_num_threads(1)
    # RankUtility and the launch checks read the launcher's variables.
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{folder}/store",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        torch.save(worker(rank, world, *args), Path(folder) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def run_ranks(worker: Callable[..., Any], *args: Any, world: int = 2) -> list[Any]:
    """``worker(rank, world, *args)`` on every rank; what each returned, in rank order."""
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(_entry, args=(world, folder, worker, args), nprocs=world, join=True)
        return [torch.load(Path(folder) / f"rank{r}.pt", weights_only=False) for r in range(world)]
