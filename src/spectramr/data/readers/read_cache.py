"""``data.caching`` for the Rust readers: a per-process cache of decoded compressed blocks.

``strategy: ram`` keeps, in each process that reads, up to ``ram_budget_mb`` MiB of decoded HDF5
chunks (filtered chunks a selection uses partly) and inflated ``.nii.gz`` streams, so a second
read of the same block skips the decode. The cache lives in ``spectramr_io`` and serves only
the Rust readers, which every loader uses. ``disk`` is not implemented.

Without ``strategy`` in the config (``auto``) the Rust readers decide per file: decoded chunks of a
chunked and compressed HDF5 dataset, and the inflated stream of a ``.nii.gz`` read one slice at a
time, are cached under the default 512 MiB budget; everything else (contiguous HDF5, a ``.nii.gz``
read whole, compressed volume bodies) is read uncached.
An explicit ``strategy: none`` turns the cache off everywhere; ``ram`` turns it on with
``ram_budget_mb``.

The budget is per process. The loader's workers are threads of one process and share one cache,
so the bound is one budget.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any

from spectramr.core import native_extension

__all__ = [
    "ReaderCachePolicy",
    "apply_reader_cache",
    "chunk_budget_bytes",
    "configure_reader_cache",
    "reader_cache_stats",
    "resolve_reader_cache",
]

logger = logging.getLogger(__name__)
STRATEGIES = ("none", "ram")
_MIB = 1 << 20
#: The budget the Rust readers give chunked compressed HDF5 data when no strategy is set.
AUTO_CHUNK_BUDGET_MB = 512
_ITEM_KNOBS = ("item_budget_mb", "item_policy", "device_item_budget_mb", "readahead_batches")
_configured_pid: int | None = None


ITEM_POLICIES = ("belady", "lru")


@dataclass(frozen=True)
class ReaderCachePolicy:
    """What the readers of one run cache: ``strategy`` (``auto``: not set) and the per-process
    budget in MiB, plus the item tier, device item tier, read-ahead and header budget (``None``: not
    declared)."""

    strategy: str
    ram_budget_mb: int
    item_budget_mb: int | None = None
    item_policy: str | None = None
    device_item_budget_mb: int | None = None
    readahead_batches: int | None = None
    header_budget_mb: int | None = None

    @property
    def enabled(self) -> bool:
        return self.strategy == "ram"

    @property
    def explicit(self) -> bool:
        """Whether a process must set a budget (``ram``, ``none`` as 0, or a declared knob)."""
        return self.strategy != "auto" or self.items_declared or self.header_budget_mb is not None

    @property
    def items_declared(self) -> bool:
        return any(
            v is not None
            for v in (
                self.item_budget_mb,
                self.item_policy,
                self.device_item_budget_mb,
                self.readahead_batches,
            )
        )


def resolve_reader_cache(caching: Any) -> ReaderCachePolicy:
    """The policy for ``data.caching``; raises on what cannot run."""
    declared = getattr(caching, "model_fields_set", {"strategy"})
    items = {k: getattr(caching, k) for k in _ITEM_KNOBS if k in declared}
    if items.get("item_policy", ITEM_POLICIES[0]) not in ITEM_POLICIES:
        raise ValueError(
            f"data.caching.item_policy must be one of {ITEM_POLICIES}, got {items['item_policy']!r}"
        )
    if items:
        native_extension.extension_for(
            "data.caching item tier",
            ("reader_cache_configure_items", "reader_cache_configure_device_items",
             "reader_cache_configure_readahead"),
        )
    if "header_budget_mb" in declared:
        items["header_budget_mb"] = int(caching.header_budget_mb)
        native_extension.extension_for(
            "data.caching.header_budget_mb", ("reader_cache_configure_memo",)
        )
    strategy = caching.strategy
    if "strategy" not in declared:
        return ReaderCachePolicy("auto", AUTO_CHUNK_BUDGET_MB, **items)
    if strategy not in STRATEGIES:
        raise ValueError(f"data.caching.strategy must be one of {STRATEGIES}, got {strategy!r}")
    if strategy == "ram":
        native_extension.extension_for("data.caching.strategy: ram", ("reader_cache_configure",))
    return ReaderCachePolicy(strategy, int(caching.ram_budget_mb), **items)


def _configure_items(native: Any, policy: ReaderCachePolicy) -> None:
    """Apply the declared item-tier knobs (the extension keeps the first call per process)."""
    if policy.item_budget_mb is not None or policy.item_policy is not None:
        native.reader_cache_configure_items(
            (policy.item_budget_mb or 0) * _MIB, policy.item_policy or ITEM_POLICIES[0]
        )
    if policy.device_item_budget_mb is not None:
        native.reader_cache_configure_device_items(policy.device_item_budget_mb * _MIB)
    if policy.readahead_batches is not None:
        native.reader_cache_configure_readahead(policy.readahead_batches)


def configure_reader_cache(policy: ReaderCachePolicy, *, bound_mb: int | None = None) -> None:
    """Set this process's budget (first call wins in the extension) and log it once per process."""
    global _configured_pid
    if not policy.explicit:
        return
    native = native_extension.spectramr_io
    if policy.items_declared:
        _configure_items(native_extension.extension_for("the reader cache"), policy)
    if policy.header_budget_mb is not None:
        extension = native_extension.extension_for("the reader cache")
        extension.reader_cache_configure_memo(policy.header_budget_mb * _MIB)
    if policy.strategy == "auto":
        return
    if not policy.enabled:
        # Off: only an installed extension has a cache to turn off.
        if native is not None:
            native.reader_cache_configure(0)
        return
    native = native_extension.extension_for("the reader cache")
    native.reader_cache_configure(policy.ram_budget_mb * _MIB)
    if _configured_pid == os.getpid():
        return
    _configured_pid = os.getpid()
    mb = policy.ram_budget_mb
    bound = "" if bound_mb is None else f"; bound {bound_mb} MiB"
    msg = f"[reader-cache] pid {os.getpid()} strategy=ram budget={mb} MiB{bound}"
    if logger.hasHandlers():
        logger.info(msg)
    else:
        # A process may have no logging configured; stderr reaches the job's error log.
        sys.stderr.write(msg + "\n")


def chunk_budget_bytes(caching: Any, *, plane: bool = False) -> int:
    """The per-process bytes a filtered HDF5 chunk is cached under: 0 under ``none``."""
    policy = resolve_reader_cache(caching)
    return 0 if policy.strategy == "none" else policy.ram_budget_mb * _MIB


def reader_cache_stats() -> dict[str, int]:
    """This process's counters (hits, misses, inserts, evictions, oversize, bytes, budget)."""
    native = native_extension.extension_for("the reader cache")
    return dict(native.reader_cache_stats())


def apply_reader_cache(
    caching: Any, num_workers: int, persistent_workers: bool = True, plane: bool = False
) -> dict[str, Any]:
    """Resolve, configure this process, and return the provenance stamp of what was applied.

    ``plane``: the build is the plane's, whose ``num_workers`` are threads sharing this process's
    cache. Otherwise each worker is a process with its own cache and, without persistent workers,
    each epoch starts in fresh workers, so nothing is hit across epochs.
    """
    policy = resolve_reader_cache(caching)
    processes = 1 if plane else num_workers + 1
    bound_mb = processes * policy.ram_budget_mb
    configure_reader_cache(policy, bound_mb=bound_mb)
    stamp = _block_stamp(policy, num_workers, persistent_workers, plane, bound_mb)
    if policy.items_declared:
        stamp["item_tier"] = {k: getattr(policy, k) for k in _ITEM_KNOBS}
    if policy.header_budget_mb is not None:
        stamp["header_budget_mb"] = policy.header_budget_mb
    return stamp


def _block_stamp(
    policy: ReaderCachePolicy, num_workers: int, persistent_workers: bool, plane: bool, bound_mb: int
) -> dict[str, Any]:
    workers = {
        "reader": "native",
        "num_workers": num_workers,
        "workers": "threads" if plane else "processes",
        "scope": "one_process_shared_by_threads" if plane else "per_process",
    }
    if policy.strategy == "auto":
        return {
            "strategy": "auto",
            "applied": "per_file",
            "chunked_compressed_hdf5": {"cached": True, "ram_budget_mb": policy.ram_budget_mb},
            "contiguous_hdf5": {"cached": False},
            "nifti_gz_slices": {"cached": True, "ram_budget_mb": policy.ram_budget_mb},
            "nifti_gz_whole_and_volume_bodies": {"cached": False},
            **workers,
            "total_bound_mb": bound_mb,
            "equivalence_to_uncached": "bitwise",
        }
    if not policy.enabled:
        return {"strategy": "none", "applied": False}
    return {
        "strategy": "ram",
        "applied": True,
        "ram_budget_mb": policy.ram_budget_mb,
        **workers,
        "total_bound_mb": bound_mb,
        "kept_across_epochs": True if plane else bool(persistent_workers),
        "equivalence_to_uncached": "bitwise",
        "caches": "decoded filtered HDF5 chunks used partly; inflated .nii.gz streams",
    }
