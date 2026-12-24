"""One row of the training metrics CSV: host transfer, scheduler learning rates, the sink."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable
from typing import Any

import torch

from spectramr.core.metrics.scalar_transfer import fuse_to_host

# Keys the STEP EXECUTOR mints, not the strategy: ``execute_step`` records every
# step config's loss as ``f"{name}_loss"`` (``step_executor.py``) using the
# config's own ``name``, and 17 sites name theirs ``generator`` or
# ``discriminator`` (the single-step default is in ``base.py``). That dict is
# what SEEDS ``result``, before ``get_last_metrics()`` merges the
# strategy's own keys on top.
#
# Each of these is an EXACT alias of a total the strategy already stamps --
# ``generator_loss`` is the same tensor as ``g_total_loss`` (the g-closure
# returns ``g_total``), ``discriminator_loss`` the same as ``d_total_loss``.
# Verified numerically on ``experiment_11_attention_none``: equal at all nine
# logged points.
#
# They are deliberately given NO column. A column would entrench a duplicate
# rather than fix it, and nothing is lost -- the identical value lands in the
# strategy-stamped name. Electing the single owner between the executor's
# ``{name}_loss`` and the strategy's ``{g,d}_total_loss`` is non-negotiable 17
# work with adversarial-wide blast radius, tracked in #1687; it is not this
# module's to make unilaterally. Until then the discard check below reports
# them as KNOWN aliases rather than as an unexplained resolver disagreement.
#
# When #1687 lands, DELETE this set and the classification branch that reads
# it -- they exist only to make the deferral legible, and an exclusion set that
# outlives its reason is how an allowlist is born.
_EXECUTOR_ALIAS_KEYS = frozenset({"generator_loss", "discriminator_loss"})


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


def classify_discarded_keys(discarded: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split discarded CSV keys into KNOWN executor aliases and unexplained ones.

    This does not suppress anything -- both halves are reported. The split
    exists so a reader can tell a decision from a defect: a known alias costs
    nothing (its value reaches the CSV under the strategy-stamped name), while
    an unexplained key is unrecoverable data loss and a real disagreement
    between the header resolver and the loop.

    Returns:
        ``(known_aliases, unexplained)``, each sorted.
    """
    keys = set(discarded)
    return sorted(keys & _EXECUTOR_ALIAS_KEYS), sorted(keys - _EXECUTOR_ALIAS_KEYS)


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
