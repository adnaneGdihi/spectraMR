"""How many cores one rank needs, from the CPU profile a run measured (``core.cpu_meter``).

The training thread is never buffered, so it gets a whole core. The loader and the writers work
behind queues, so their mean load plus headroom is enough. Phases follow one another, so the
answer is the largest phase total, not the sum over tasks.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["core_demand", "read_recommendation"]

logger = logging.getLogger(__name__)

#: Work done behind a queue. Everything else runs in the training thread's critical path.
BUFFERED = (
    "loader",
    "snapshot_writer",
    "checkpoint_writer",
    "image_writer",
    "tensorboard",
    "meter",
)
HEADROOM = 1.25
MIN_CORES = 2
#: A phase shorter than this share of the run is absorbed by the queues and sets no core count.
MIN_PHASE_SHARE = 0.05
#: Less measured time than this says nothing about the run.
MIN_MEASURED_S = 60.0
#: Share of a phase the training thread may wait on background work before it counts as starved.
WAIT_LIMIT = 0.05
BUSY = 0.8


def core_demand(
    profile: dict[str, Any],
    granted: int | None,
    *,
    reserved_cores: int = 0,
    loader_threads: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """The cores this rank needs and why; ``recommended_cpus`` is None on too short a run.

    ``reserved_cores`` is what the worker clamp subtracts from a grant, and ``loader_threads``
    the configured loader threads per phase: a smaller grant also takes threads away.
    """
    phases = {k: v for k, v in profile["phases"].items() if k != "startup" and v["wall_s"] > 0}
    wall = sum(p["wall_s"] for p in phases.values())
    out: dict[str, Any] = {"granted_cpus": granted, "recommended_cpus": None}
    if wall < MIN_MEASURED_S:
        return {**out, "reason": f"only {wall:.0f} s measured, {MIN_MEASURED_S:.0f} s needed"}

    needs, notes = {}, {}
    for name, p in phases.items():
        load = p["cores"]
        buffered = sum(load.get(t, 0.0) for t in BUFFERED)
        need = max(1.0, sum(load.values()) - buffered) + HEADROOM * buffered
        threads = math.ceil(HEADROOM * load.get("loader", 0.0))
        if threads > 1:
            need = max(need, threads + reserved_cores)
        waited = sum(p["main_waited_s"].values()) / p["wall_s"]
        if granted and waited > WAIT_LIMIT:
            if sum(load.values()) >= BUSY * granted:
                # The grant itself held the background work back, so its load reads too low.
                need = max(need, granted + 2)
                notes[name] = f"the training thread waited {waited:.0%} on a full grant"
            else:
                # Storage or the thread count is the limit: keep the threads, not idle cores.
                kept = (loader_threads or {}).get(name, 0) + reserved_cores
                need = max(need, min(granted, kept))
                notes[name] = f"the training thread waited {waited:.0%} while cores were idle"
        needs[name] = need
    sized = [k for k in needs if phases[k]["wall_s"] >= MIN_PHASE_SHARE * wall]
    limiting = max(sized, key=needs.__getitem__)
    used = sum(sum(p["cores"].values()) * p["wall_s"] for p in phases.values()) / wall
    reason = f"phase {limiting!r} needs {needs[limiting]:.2f} cores"
    return {
        **out,
        "recommended_cpus": max(MIN_CORES, math.ceil(needs[limiting])),
        "used_cpus_mean": round(used, 2),
        "cpu_efficiency": round(used / granted, 3) if granted else None,
        "need_by_phase": {k: round(v, 2) for k, v in needs.items()},
        "limiting_phase": limiting,
        "waits": notes,
        "reason": "; ".join([reason, *(f"in {k!r} {v}" for k, v in notes.items())]),
    }


def read_recommendation(run_dir: Path) -> int | None:
    """``recommended_cpus`` (per rank) of the run in ``run_dir``; None when it measured none."""
    path = run_dir / "run_summary.json"
    if not path.is_file():
        return None
    try:
        summary = json.loads(path.read_text())
    except ValueError:
        logger.warning("[CPU] %s is not valid JSON (a run cut off while writing it?)", path)
        return None
    demand = (summary.get("cpu_profile") or {}).get("demand") or {}
    return demand.get("recommended_cpus")
