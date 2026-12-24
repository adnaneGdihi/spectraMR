"""Public staging calls: copy sources under the per-user stage and return the staged paths.

Each call's files form one set. The set is leased (shared flock, held for the process lifetime)
before any copy is checked, inside a shared eviction region, and each file is then copied inside a
region of its own. Eviction runs before the lease, under the exclusive side of the same lock, and
never removes a leased set.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import room
from .evict import evict_lru, remove_stale_partials
from .layout import (
    VERSION_PREFIX,
    StagingNoSpaceError,
    dest_path,
    file_key,
    set_key,
    set_key_of,
    stage_dir,
)
from .locks import acquire_set_lease, copy_region, exclusive
from .report import StageReport, record
from .transfer import complete, ensure_copy

logger = logging.getLogger(__name__)

_GB = 1e9
_H5_SUFFIXES = frozenset({".h5", ".hdf5"})


def _report(stage: Path, files: int, **kw: Any) -> StageReport:
    return StageReport(root=str(stage), files=files, versioned=files, **kw)


@dataclass(frozen=True)
class _SetPlan:
    """One set before any copy: where each source goes, and whether what is missing fits."""

    stage: Path
    dests: dict[Path, Path]
    needed: int
    evicted: int
    freed: int
    fits: bool


def _make_room(
    cfg: Any, stage: Path, needed: int, free: int, protected: Iterable[Path]
) -> tuple[int, int, bool]:
    """``(sets_evicted, bytes_freed, fits)``: evicts only under ``when_full: evict``."""
    deficit = needed + cfg.min_free_gb * _GB - free
    if deficit <= 0:
        return 0, 0, True
    if cfg.when_full != "evict":
        return 0, 0, False
    with exclusive(stage):
        remove_stale_partials(stage)
        removed, freed = evict_lru(stage, deficit, cfg.evict_min_age_hours * 3600, protected)
    return removed, freed, freed >= deficit


def _plan_set(
    cfg: Any,
    sources: list[Path],
    stats: dict[Path, Any],
    dest_of: Callable[[Path, Path], Path],
    *,
    memory: bool = False,
) -> _SetPlan:
    """Where the set goes, and room for it beside the copies already queued.

    With ``memory``, a stage on a RAM disk is also held to the memory limits. The job's own limit
    comes first: evicting other jobs' copies does not raise it.
    """
    stage = stage_dir(cfg)
    dests = {s: dest_of(stage, s) for s in sources}
    needed = sum(stats[s].st_size for s in sources if not complete(dests[s], stats[s].st_size))
    removed, freed, fits = (0, 0, True)
    if needed:
        wanted = needed + room.queued(stage)
        job = room.job_left(stage) if memory else None
        if job is not None and wanted + cfg.min_free_gb * _GB > job:
            fits = False
        else:
            free = room.shared_free(stage) if memory else shutil.disk_usage(stage).free
            removed, freed, fits = _make_room(cfg, stage, wanted, free, dests.values())
    return _SetPlan(stage, dests, needed, removed, freed, fits)


def _stage(
    cfg: Any,
    sources: list[Path],
    stats: dict[Path, Any],
    dest_of: Callable[[Path, Path], Path],
) -> tuple[dict[Path, Path], StageReport]:
    """Stage one set: ``dest_of(stage, source)`` names each copy; the set is leased as one."""
    started = time.perf_counter()
    plan = _plan_set(cfg, sources, stats, dest_of)
    if not plan.fits:
        return _no_room(cfg, plan, sources, started)
    stage, dests = plan.stage, plan.dests

    members = list(dests.values())
    with copy_region(stage):
        if members:
            acquire_set_lease(stage, set_key_of(members), members)

    def stage_one(src: Path) -> tuple[bool, int]:
        with copy_region(stage):  # per file, so an evictor waits for a file and not for the set
            dests[src].parent.mkdir(parents=True, exist_ok=True)
            return ensure_copy(stage, src, dests[src], stats[src])

    with ThreadPoolExecutor(max_workers=cfg.threads) as pool:
        outcomes = list(pool.map(stage_one, sources))

    copied = [n for did_copy, n in outcomes if did_copy]
    report = _report(
        stage,
        len(sources),
        copied=len(copied),
        reused=len(sources) - len(copied),
        bytes_copied=sum(copied),
        seconds=time.perf_counter() - started,
        evicted=plan.evicted,
        bytes_evicted=plan.freed,
    )
    record(report)
    logger.info("[STAGING] %s", report.summary())
    return dests, report


def _no_room(
    cfg: Any, plan: _SetPlan, sources: list[Path], started: float
) -> tuple[dict[Path, Path], StageReport]:
    stage, needed, removed, freed = plan.stage, plan.needed, plan.evicted, plan.freed
    policy = cfg.when_full_after_evict if cfg.when_full == "evict" else cfg.when_full
    message = (
        f"data.staging: {len(sources)} file(s) need {needed / _GB:.1f} GB under {stage}; "
        f"after evicting {removed} entr{'y' if removed == 1 else 'ies'} "
        f"({freed / _GB:.1f} GB) it still lacks room with min_free_gb={cfg.min_free_gb}."
    )
    if policy == "raise":
        raise StagingNoSpaceError(message)
    logger.warning("%s Reading the shared filesystem in place (policy=%s).", message, policy)
    report = _report(
        stage,
        len(sources),
        copied=0,
        reused=0,
        bytes_copied=0,
        seconds=time.perf_counter() - started,
        in_place=True,
        evicted=removed,
        bytes_evicted=freed,
    )
    record(report)
    return {s: s for s in sources}, report


def _require_files(paths: Sequence[Path]) -> None:
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"data.staging: {len(missing)} input file(s) do not exist, e.g. {missing[0]}"
        )


def stage_files(sources: Iterable[Path | str], cfg: Any) -> tuple[dict[Path, Path], StageReport]:
    """Copy ``sources`` under ``cfg.root`` and return ``{source: staged}`` plus a report.

    ``cfg`` is a :class:`DataStagingConfigSchema`. A missing source raises
    ``FileNotFoundError``. A set that does not fit is evicted into (``when_full: evict``),
    raises :class:`StagingNoSpaceError` (``raise``), or is read in place with a warning
    (``read_in_place``, or ``when_full_after_evict`` when eviction did not free enough).
    """
    unique = sorted({Path(s) for s in sources})
    _require_files(unique)
    stats = {s: s.stat() for s in unique}
    return _stage(cfg, unique, stats, lambda st, s: dest_path(st, s, file_key(stats[s])))


def stage_path_lists(
    cfg: Any, *lists: Sequence[Path]
) -> tuple[list[list[Path]], StageReport | None]:
    """``lists`` with every path replaced by its staged copy; unchanged when ``cfg.mode`` is off."""
    if cfg.mode == "off":
        return [list(entries) for entries in lists], None
    mapping, report = stage_files([p for entries in lists for p in entries], cfg)
    return [[mapping[Path(p)] for p in entries] for entries in lists], report


def _checked_rel(rel: str) -> str:
    path = Path(rel)
    if not rel or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"data.staging: relative path must stay under the root, got {rel!r}")
    return path.as_posix()


def stage_tree(cfg: Any, root: str | Path, rel_paths: Iterable[str]) -> str:
    """Stage ``root``'s files ``rel_paths`` into one directory and return it.

    Files that must sit side by side (a header next to its data, a coil-map tree, a nested
    layout that readers resolve by relative path) go through here. The copies keep their
    relative paths under one versioned directory ``<stage>/<root>/@<set digest>/``, the digest
    covers every member's path, size and mtime, and the whole set is leased and evicted as one.
    Independent files go through :func:`stage_files` instead.

    A missing member raises ``FileNotFoundError``: a partial tree would be read as if complete.
    ``mode: off`` returns ``root`` unchanged.
    """
    root = Path(root)
    if cfg.mode == "off":
        return str(root)
    rels = sorted({_checked_rel(r) for r in rel_paths})
    if not rels:
        return str(root)
    files = [root / r for r in rels]
    _require_files(files)
    stats = {f: f.stat() for f in files}
    digest = set_key([(r, stats[root / r]) for r in rels])
    tree_rel = Path(str(root.resolve()).lstrip(os.sep))
    rel_of = dict(zip(files, rels, strict=True))

    def dest_of(stage: Path, src: Path) -> Path:
        return stage / tree_rel / f"{VERSION_PREFIX}{digest}" / rel_of[src]

    dests, _ = _stage(cfg, files, stats, dest_of)
    tree = dests[files[0]]
    for _ in Path(rels[0]).parts:
        tree = tree.parent
    return str(tree)


def stage_subtree(cfg: Any, root: str | Path, names: Iterable[str]) -> str:
    """The directory to read ``names`` from: ``root``, or its node-local copy of just those files.

    A name absent from ``root`` stays absent in the copy, so the caller's missing-file policy
    is unchanged. Use :func:`stage_tree` when a missing member must be an error.
    """
    root = Path(root)
    present = [n for n in sorted(set(names)) if (root / n).is_file()]
    return stage_tree(cfg, root, present)


def stage_index_records(
    cfg: Any, *indices: Sequence[dict[str, Any]], key: str = "primary_path"
) -> list[list[dict[str, Any]]]:
    """Index records with ``record[key]`` pointing at the staged copy; HDF5 files only.

    Records are copied, never edited in place. A record whose file is not HDF5 keeps its
    path: those are read whole and sequentially, which a copy does not speed up.
    """
    if cfg.mode == "off":
        return [list(records) for records in indices]
    wanted = [
        Path(r[key]) for records in indices for r in records if Path(r[key]).suffix in _H5_SUFFIXES
    ]
    mapping, _ = stage_files(wanted, cfg) if wanted else ({}, None)
    return [
        [{**r, key: str(mapping.get(Path(r[key]), r[key]))} for r in records] for records in indices
    ]
