"""The data checks of batches a chain finished on the device, read without waiting for the device.

The host collate raises on a NaN or infinite batch before the step sees it. On the device that
answer would cost a wait per batch, so a :class:`FinishedBatch` carries its :class:`BatchChecks`:
the stages' own data checks (``spectramr_io.gpu.take``) and the non-finite flags, both on their way
to pinned memory. The feed calls :func:`handed_over` when the consumer takes the batch, so a
prefetched batch nobody used is never held against a checkpoint. :func:`settle` reads what has
arrived, or waits for all of it with ``block=True`` before a checkpoint is written.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.device_backend import backend_for
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "BatchChecks",
    "FinishedBatch",
    "check_batch",
    "discard",
    "handed_over",
    "settle",
    "take_status",
]


def take_status(device: torch.device) -> Any:
    """The status of the stages run on ``device``'s current stream since the last take."""
    return extension_submodule("the device transform chain", "gpu", ("take",)).take(device)


class BatchChecks:
    """One batch's stage status and, when ``keys`` is not empty, its finite flags in pinned memory."""

    def __init__(self, samples: list[str], status: Any, keys=(), flags=None, event=None) -> None:
        self._samples, self._status = samples, status
        self._keys, self._flags, self._event = keys, flags, event

    def ready(self) -> bool:
        return self._status.ready() and (self._event is None or self._event.query())

    def read(self) -> None:
        """Raise the batch's failed check; waits for it when it is not :meth:`ready`."""
        self._status.check()
        if self._event is None:
            return
        self._event.synchronize()
        bad = [k for k, ok in zip(self._keys, self._flags.tolist(), strict=True) if not ok]
        if bad:
            raise ValueError(
                f"NaN or infinite values in batch keys {bad} after the device transform chain "
                f"(samples {self._samples}). Fix the data or set data.collation.validate_nans: "
                "false."
            )


class FinishedBatch(dict):
    """A batch the device chain finished, with the checks it still owes."""

    def __init__(self, batch: Mapping[str, Any], checks: BatchChecks) -> None:
        super().__init__(batch)
        self.checks = checks


def check_batch(
    batch: Mapping[str, Any], samples: list[str], device: torch.device, *, values: bool = True
) -> BatchChecks:
    """The checks of ``batch``, issued on ``device``'s current stream (``values=False``: only what
    its stages report). Nothing waits for the device."""
    status = take_status(device)
    keys, flags, seen = [], [], set()
    for key, v in batch.items() if values else ():
        if not isinstance(v, torch.Tensor) or not (v.is_floating_point() or v.is_complex()):
            continue
        where = (v.data_ptr(), v.shape, v.dtype)
        # By type: the run's ``cuda`` and a tensor's ``cuda:0`` are not equal devices.
        if where in seen or v.device.type != device.type:
            continue
        seen.add(where)
        keys.append(key)
        flags.append(torch.isfinite(v).all())
    if not flags:
        return BatchChecks(samples, status)
    backend = backend_for(device)
    host = torch.empty(len(flags), dtype=torch.bool, pin_memory=backend.pins_host_memory)
    host.copy_(torch.stack(flags), non_blocking=True)
    return BatchChecks(samples, status, keys, host, backend.record_event(device))


#: The checks of the batches handed over and not read yet, oldest first.
_PENDING: deque[BatchChecks] = deque()


def handed_over(batch: Any) -> Any:
    """``batch`` as the consumer gets it; from here its checks are the run's to settle."""
    if not isinstance(batch, FinishedBatch):
        return batch
    _PENDING.append(batch.checks)
    return dict(batch)


def settle(*, block: bool = False) -> None:
    """Raise the first failed check of the batches handed over whose answer has arrived; ``block``
    waits for all of them. Free when no chain has run on a device."""
    while _PENDING and (block or _PENDING[0].ready()):
        _PENDING.popleft().read()


def discard() -> None:
    """Drop every unread check: the run that owed them has ended or failed."""
    _PENDING.clear()
