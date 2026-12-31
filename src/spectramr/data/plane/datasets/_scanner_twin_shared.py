"""One simulation of a scan for every pass that scores it: inside :func:`shared_scans`, a scan of
the same scanner config and seeds is kept and handed out again. Off outside it."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, NamedTuple

__all__ = ["ScanStore", "SharedScan", "shared_scan", "shared_scans"]


class SharedScan(NamedTuple):
    """The tissue maps of a patient, the field it was scanned at and the acquisition."""

    maps: Any
    field_t: float
    scan: Any  # an ``Acquisition``
    truth: Any = None  #: further targets of the task


class ScanStore:
    """What was simulated inside one :func:`shared_scans` block, by config and seeds."""

    def __init__(self) -> None:
        self._kept: dict[tuple[Any, ...], Any] = {}

    def serve(self, key: tuple[Any, ...], simulate: Callable[[], Any]) -> Any:
        if key not in self._kept:
            self._kept[key] = simulate()
        return self._kept[key]

    def acquisitions(self) -> list[Any]:
        return [kept.scan for kept in self._kept.values() if isinstance(kept, SharedScan)]

    def replace_coil_maps(self, replace: Callable[[Any], Any]) -> None:
        """Hand out ``replace(coils)`` as the coil maps of every scan kept so far."""
        for key, kept in self._kept.items():
            if isinstance(kept, SharedScan):
                scan = kept.scan._replace(coils=replace(kept.scan.coils))
                self._kept[key] = kept._replace(scan=scan)


# A module global, not a ContextVar: the feed's prefetch thread builds items too.
_STORE: list[ScanStore] = []


@contextmanager
def shared_scans() -> Generator[ScanStore]:
    """Keep what is simulated inside the block."""
    store = ScanStore()
    _STORE.append(store)
    try:
        yield store
    finally:
        _STORE.remove(store)


def shared_scan(config: Any, key: tuple[Any, ...], simulate: Callable[[], Any]) -> Any:
    """``simulate()``, or the value it gave before for this ``config`` and ``key``."""
    if not _STORE:
        return simulate()
    return _STORE[-1].serve((config.model_dump_json(), *key), simulate)
