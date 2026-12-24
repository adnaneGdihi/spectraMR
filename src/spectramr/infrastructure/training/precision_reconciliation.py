"""One owner for how the data precision and the training precision meet.

``data.precision.mode`` declares the HELD precision: the dtype of what persists between
steps (reader cache, patch queue, collated batch, pinned memory, host-to-device copy).
``optimization.precision`` declares the training precision, which is the COMPUTE precision:
every transform and FFT of the chain works in it, and the model sees it. It is float32
unless a run declares otherwise, and no knob declares a float64 training run today, so
``double`` data is read in float64 and cast down once at the chain entry (declared in the stamp).

:func:`apply_reconciled_precision` decides both once per run, before any dataset is built,
hands the compute dtype to the data layer (``data.precision.declare_compute``) and keeps the
record that ``provenance()`` stamps. The lift of held float16 data to compute on the device is
the data layer's (``data/collation/device_lift.py``, run by the training step and validation staging).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.precision import PrecisionPlan, declare_compute, declared_compute, plan_for
from spectramr.infrastructure.training.mixed_precision import resolve_amp_precision

_HELD_REAL = {"single": torch.float32, "double": torch.float64, "half": torch.float16}
_COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}


@dataclass(frozen=True)
class ReconciledPrecision:
    """The run's precision decisions; see the module docstring."""

    data_mode: str
    held_real: torch.dtype | None  # None: ``header``, each file keeps its own floating dtype
    compute_real: torch.dtype
    model_input_dtype: torch.dtype
    loss_dtype: torch.dtype
    amp_enabled: bool
    amp_dtype: str | None
    training_declared: dict[str, Any]

    @property
    def compute_complex(self) -> torch.dtype:
        return _COMPLEX[self.compute_real]

    @property
    def chain_entry_cast(self) -> str | None:
        """The one declared cast down at the chain entry, when held is wider than compute."""
        if self.held_real == torch.float64 and self.compute_real == torch.float32:
            return "float64->float32 and complex128->complex64, once at the chain entry"
        return None

    def provenance(self) -> dict[str, Any]:
        return {
            "data_declared": {"mode": self.data_mode},
            "training_declared": dict(self.training_declared),
            "reconciled": {
                "held_real": "as stored" if self.held_real is None else str(self.held_real),
                "compute_real": str(self.compute_real),
                "compute_complex": str(self.compute_complex),
                "model_input_dtype": str(self.model_input_dtype),
                "loss_dtype": str(self.loss_dtype),
                "amp_enabled": self.amp_enabled,
                "amp_dtype": self.amp_dtype,
                "chain_entry_cast": self.chain_entry_cast,
            },
        }


def reconcile_precision(data_mode: str, precision: Any) -> ReconciledPrecision:
    """Reconcile ``data.precision.mode`` with an ``optimization.precision`` block."""
    PrecisionPlan(data_mode)  # validates the mode
    enabled, amp = resolve_amp_precision(bool(precision.enabled), precision.dtype)
    return ReconciledPrecision(
        data_mode=data_mode,
        held_real=_HELD_REAL.get(data_mode),
        compute_real=torch.float32,
        model_input_dtype=torch.float32,
        loss_dtype=torch.float32,
        amp_enabled=enabled,
        amp_dtype=amp if enabled else None,
        training_declared={"enabled": bool(precision.enabled), "dtype": precision.dtype},
    )


_active: ReconciledPrecision | None = None


def apply_reconciled_precision(config: Any) -> dict[str, Any]:
    """Reconcile ``config``, declare the compute dtype to the data layer, return the stamp.

    Resolving the data plan here refuses a contradictory ``data`` block before anything is read.
    """
    global _active
    record = reconcile_precision(config.data.precision.mode, config.optimization.precision)
    declare_compute(record.compute_real)
    plan_for(config.data)
    _active = record
    return record.provenance()


@contextmanager
def scoped_to_run() -> Iterator[None]:
    """Restore the declared compute dtype and the active record when the run ends, however it ends.

    Both are process-wide, so a run that returned would otherwise leave its declaration to every
    later data build in the process.
    """
    global _active
    prior_record, prior_compute = _active, declared_compute()
    try:
        yield
    finally:
        declare_compute(prior_compute)
        _active = prior_record


def active_reconciled() -> ReconciledPrecision | None:
    """The record of this process's run, or ``None`` when no run reconciled one."""
    return _active


__all__ = [
    "ReconciledPrecision",
    "active_reconciled",
    "apply_reconciled_precision",
    "reconcile_precision",
    "scoped_to_run",
]
