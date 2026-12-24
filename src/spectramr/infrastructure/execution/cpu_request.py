"""``cpus_per_task: auto``: request the cores an earlier run of the same arm measured."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from pathlib import Path

from spectramr.core.cpu_demand import read_recommendation
from spectramr.infrastructure.execution.backends import ResourceSpec

__all__ = ["AUTO_CPUS", "resolve_cpus_per_task"]

logger = logging.getLogger(__name__)

AUTO_CPUS = "auto"
#: Requested when no earlier run measured its need.
DEFAULT_CPUS_PER_TASK = ResourceSpec.cpus_per_task


def _parse(value: str | int) -> int | str:
    """``"auto"`` or a positive integer; anything else raises."""
    if value == AUTO_CPUS:
        return AUTO_CPUS
    try:
        cpus = int(value)
    except ValueError:
        cpus = 0
    if cpus < 1:
        raise ValueError(
            f"cpus_per_task must be {AUTO_CPUS!r} or a positive integer, got {value!r}"
        )
    return cpus


def resolve_cpus_per_task(
    value: str | int,
    run_dirs: Callable[[], Iterable[Path]],
    *,
    gpus: int,
    nodes: int = 1,
) -> int:
    """The number to put in ``--cpus-per-task``.

    ``auto`` takes the largest per-rank recommendation in ``run_dirs()`` times the ranks one task
    holds: one per GPU of its node (``gpus`` is the job's total). Without any recommendation it requests the default and says so.
    """
    parsed = _parse(value)
    if isinstance(parsed, int):
        return parsed
    measured = {d: n for d in run_dirs() if (n := read_recommendation(Path(d))) is not None}
    ranks = max(1, math.ceil(gpus / max(1, nodes)))
    if not measured:
        logger.warning(
            "[CPU] cpus_per_task=auto: no earlier run recorded a CPU profile; requesting the "
            "default %d. The run records one for the next submission.",
            DEFAULT_CPUS_PER_TASK * ranks,
        )
        return DEFAULT_CPUS_PER_TASK * ranks
    source = max(measured, key=measured.__getitem__)
    cpus = measured[source] * ranks
    logger.info("[CPU] cpus_per_task=auto: requesting %d, measured in %s", cpus, source)
    return cpus
