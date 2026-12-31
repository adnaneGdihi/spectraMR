"""One row of the training metrics CSV: host transfer, scheduler learning rates, the sink."""

from __future__ import annotations

import csv
import os
from typing import Any

import torch

from spectramr.core.metrics.scalar_transfer import fuse_to_host

def read_scheduler_lr(sched: Any) -> tuple[float | None, str | None]:
    """One scheduler's current LR as ``(lr, reason_it_is_missing)`` (#1682).

    Exactly one of the two is ``None``. Split out as a pure core so both
    absence paths are testable and plantable (non-negotiable 15); the code
    this replaces expressed both as ``pass``.

    It is a defect *because of* the fix above, not independently of it.
    ``resolve_scheduler_lr_columns`` now PROMISES an ``lr_<name>`` column for
    every entry in ``pipeline.schedulers``, so a scheduler that never yields a
    value leaves a promised column permanently empty -- and an always-empty
    column cannot be told apart from a column the run never reached. That is
    pitfall #15's own direction reappearing inside the change that fixes
    pitfall #15. Absence is reported here, never inferred by the reader.

    The broad ``except`` is not a silent fallback (non-negotiable 3): it does
    not substitute a value, it returns the reason so the caller can say which
    scheduler went missing and why. ``get_last_lr`` returns host floats, so
    nothing here syncs the device (non-negotiable 9).
    """
    if not hasattr(sched, "get_last_lr"):
        return None, f"{type(sched).__name__} has no get_last_lr()"
    try:
        values = sched.get_last_lr()
    except Exception as exc:  # broad by design - the reason is returned, not swallowed
        return None, f"get_last_lr() raised {type(exc).__name__}: {exc}"
    try:
        return float(values[0]), None
    except (IndexError, TypeError, ValueError, KeyError) as exc:
        return None, f"get_last_lr() returned {values!r} ({type(exc).__name__})"


def host_logged_scalars(
    losses_history: dict[str, Any], strategy: Any, *, drain_windows: bool
) -> tuple[dict[str, Any], frozenset[str]]:
    """Move a logged step's values to the host in one fused transfer.

    Real scalars go in one fused transfer; anything else keeps the per-item path,
    so a multi-element or complex tensor still raises rather than being reduced.
    With ``drain_windows`` the strategy's diagnostic windows
    (``drain_window_metrics``) join the transfer; they are returned in
    ``losses_scalar`` only, never in ``losses_history``, which also feeds divergence
    reports and the loss-schedule plateau. Returns the scalars, in the header's
    declaration order, and the window keys.
    """
    window_metrics: dict[str, torch.Tensor] = {}
    if drain_windows and hasattr(strategy, "drain_window_metrics"):
        window_metrics = strategy.drain_window_metrics()
    fusable = {
        k: v
        for k, v in losses_history.items()
        if isinstance(v, torch.Tensor) and v.numel() == 1 and not torch.is_complex(v)
    }
    fusable.update(window_metrics)
    scalars = {
        k: v.item() if isinstance(v, torch.Tensor) else v
        for k, v in losses_history.items()
        if k not in fusable
    }
    if fusable:
        scalars.update(zip(fusable, fuse_to_host(list(fusable.values())), strict=True))
    ordered = {k: scalars[k] for k in (*losses_history, *window_metrics)}
    return ordered, frozenset(window_metrics)


class _CsvRowSink:
    """Append rows to the training CSV through one handle opened on first use.

    Each row is flushed so readers see complete rows without waiting for
    ``close``; the owner of the loop's ``ExitStack`` closes it on every exit.
    """

    def __init__(self, path: str | os.PathLike[str], fieldnames: list[str]) -> None:
        self._path = path
        self._fieldnames = fieldnames
        self._fh: Any = None
        self._writer: csv.DictWriter | None = None

    def write(self, row: dict[str, Any]) -> None:
        if self._fh is None or self._writer is None:
            self._fh = open(self._path, "a", newline="")  # noqa: SIM115 -- held open across rows
            self._writer = csv.DictWriter(
                self._fh, fieldnames=self._fieldnames, extrasaction="ignore"
            )
        try:
            self._writer.writerow(row)
            self._fh.flush()
        except Exception:
            # Drop the handle so the next row reopens in append mode instead of
            # writing through a stream left in an unknown state; the caller
            # logs the failure.
            try:
                self.close()
            except OSError:
                self._fh = self._writer = None
            raise

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = self._writer = None
