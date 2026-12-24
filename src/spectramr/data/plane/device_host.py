"""A device chain's batches back on the host, for a caller that keeps them or moves them itself.

Calibration and the checkpoint operations hold a whole cohort and move one batch at a time, and the
sanity check repeats one batch. Iterating the loader would give them the host chain's batches while
the run's stamp says the device, so :func:`host_batches` runs the chain on the device and copies
each batch back. Equivalence: the device feed's values in the host loader's layout. Cost: one
blocking copy per batch; the device holds one batch at a time.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from spectramr.core.native_extension import extension_submodule
from spectramr.data.batch_types import HOST_KEYS
from spectramr.data.plane.device_chain import WORK, chain_on_device, served_batches
from spectramr.data.plane.device_checks import FinishedBatch

__all__ = ["host_batches"]


class _HostBatches:
    """``loader``'s passes, each batch finished on the device, checked, and copied to the host."""

    def __init__(self, loader: Any) -> None:
        self._loader = loader
        self.chain_stamp = loader.device_chain.stamp

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        ext = extension_submodule("the device transform chain", "transfer", ("to_device",))
        device = self._loader.device_chain.device
        raw_batches = served_batches(self._loader)
        try:
            for raw in raw_batches:
                moved = ext.to_device(raw, device, True, None, frozenset({WORK}))
                done = raw[WORK].finish(moved, raw)
                if isinstance(done, FinishedBatch):
                    done.checks.read()
                yield ext.to_device(dict(done), "cpu", False, None, HOST_KEYS & done.keys())
        finally:
            raw_batches.close()


def host_batches(loader: Any) -> Any:
    """``loader``, or a view of it whose passes run its device chain and end on the host."""
    return _HostBatches(loader) if chain_on_device(loader) else loader
