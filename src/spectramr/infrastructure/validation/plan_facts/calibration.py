"""The calibration fact: the region an arm's conditioning coil maps calibrate from.

Read through the functions the audit runs: ``takes_coil_maps``, the declared
``calibration_region``, ``effective_estimation`` and ``read_guaranteed_core`` (the
ladder's core on the process the config builds), decided by ``calibration_admission``.
The proven model (``construct/calibration_region``) decides from the same facts; the
production outcome is kept beside them so the differential test can bind the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["CalibrationFact", "calibration_fact"]


@dataclass(frozen=True)
class CalibrationFact:
    """One arm's calibration facts and the audit's decision on them.

    ``region`` is the declared value as written (``None`` when undeclared). ``method``
    and ``acs_size`` are the estimator's; ``core`` is the ladder's core reading, or
    ``None`` when the decision did not need it. ``outcome`` is ``admitted``,
    ``not_checked`` or ``refused`` (``reason`` says why), or ``None`` when a fact could
    not be read (``errors``).
    """

    region: Any
    method: str | None
    acs_size: int | None
    core: Any
    outcome: str | None
    reason: str | None = None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "reverse_path.takes_coil_maps",
        "calibration_core.declared_calibration_region",
        "calibration_core.effective_estimation",
        "calibration_core_checks.read_guaranteed_core",
        "calibration_core.calibration_admission",
    )


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def calibration_fact(settings: Any) -> CalibrationFact | None:
    """The fact for an arm whose model takes coil maps; ``None`` for any other model."""
    from spectramr.infrastructure.physics.calibration_core import (
        calibration_admission,
        calibration_rows,
        declared_calibration_region,
        effective_estimation,
    )
    from spectramr.infrastructure.validation.witness.checks.calibration_core_checks import (
        read_guaranteed_core,
    )
    from spectramr.models.diffusion.reverse_path import takes_coil_maps

    if not takes_coil_maps(getattr(getattr(settings, "model", None), "model_type", None)):
        return None
    doc = settings.model_dump(mode="json")
    region = declared_calibration_region(doc)
    read: dict[str, Any] = {}

    def estimation() -> tuple[str, int]:
        read["estimation"] = effective_estimation(doc)[:2]
        return read["estimation"]

    def core() -> Any:
        read["core"] = read_guaranteed_core(doc, settings)
        return read["core"]

    try:
        admission = calibration_admission(True, region, estimation, core, calibration_rows(doc))
        method, acs = read.get("estimation") or estimation()
    except Exception as exc:  # observe-only: the audit reports it itself
        return CalibrationFact(region, None, None, None, None, errors=(("admission", _error(exc)),))
    return CalibrationFact(
        region, method, acs, read.get("core"), admission.outcome, admission.reason
    )
