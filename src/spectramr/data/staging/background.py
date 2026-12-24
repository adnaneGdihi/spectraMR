"""Copies made while the run reads (``data.staging.when: during``).

The records keep their source paths. Copy threads take the files in the order the loader's pass
first uses them (:func:`note_pass`), then the rest, and register each finished copy with
spectramr_io, whose readers open the copy from then on and the source until then. A file that
cannot be copied stays on the shared filesystem; one warning counts them. Copies start with the
first pass, since only that fixes the order.

Locks as in ``api``: the set is leased before any copy, and the eviction lock is held shared for one
file at a time, so a set queued while copies run can still evict.
"""

from __future__ import annotations

import atexit
import logging
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import copier
from .api import _no_room, _plan_set, _require_files
from .copier import BackgroundStager
from .layout import dest_path, file_key, set_key_of
from .locks import acquire_set_lease, copy_region
from .transfer import complete

logger = logging.getLogger(__name__)

_GB = 1e9
_ACTIVE: BackgroundStager | None = None
#: What the run's routes copied before the first batch, for provenance.
_STAYED: list[str] = []


def enqueue(cfg: Any, sources: Iterable[Path | str]) -> None:
    """Lease ``sources``' copies as one set and queue them for the copy threads.

    Room is checked here for the whole set, by ``when_full`` as for a copy made before the run.
    """
    global _ACTIVE
    unique = sorted({Path(s) for s in sources})
    stager = _ACTIVE or BackgroundStager(cfg.threads)
    unique = [s for s in unique if not stager.knows(str(s))]
    if not unique:
        return
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=cfg.threads) as pool:
        found = list(pool.map(lambda p: p.stat() if p.is_file() else None, unique))
    if None in found:
        _require_files(unique)
    stats = dict(zip(unique, found, strict=True))
    plan = _plan_set(
        cfg, unique, stats, lambda st, s: dest_path(st, s, file_key(stats[s])), memory=True
    )
    if not plan.fits:
        _no_room(cfg, plan, unique, started)
        return
    members = list(plan.dests.values())
    with copy_region(plan.stage):
        acquire_set_lease(plan.stage, set_key_of(members), members)
    _ACTIVE = stager
    stager.add(
        {
            str(s): copier.Job(
                stage=plan.stage,
                dest=d,
                key=file_key(stats[s]),
                size=(size := stats[s].st_size),
                owed=0 if complete(d, size) else size,
                min_free=cfg.min_free_gb * _GB,
            )
            for s, d in plan.dests.items()
        }
    )


def note_pass(dataset: Any, batches: Sequence[Sequence[int]]) -> None:
    """The loader's hook: ``batches`` of ``dataset`` indices are about to be read in this order."""
    if _ACTIVE is not None:
        _ACTIVE.start_pass(dataset, batches)


def stays_before(cfg: Any, route: str, what: str) -> None:
    """Say that ``route`` copies ``what`` before the first batch although ``when`` is ``during``."""
    if cfg.when != "during":
        return
    note = f"{route}: {what}"
    if note not in _STAYED:
        _STAYED.append(note)
        logger.info("[STAGING] copied before the first batch, not during the run: %s", note)


def snapshot() -> dict[str, Any] | None:
    """What the copy threads did so far; ``None`` when nothing is queued."""
    return None if _ACTIVE is None else _ACTIVE.snapshot()


def stayed_before() -> list[str]:
    return list(_STAYED)


@atexit.register
def close() -> dict[str, Any] | None:
    """Stop the run's copy threads; what they did, or ``None`` when nothing was queued."""
    global _ACTIVE
    stager, _ACTIVE = _ACTIVE, None
    _STAYED.clear()
    return None if stager is None else stager.close()
