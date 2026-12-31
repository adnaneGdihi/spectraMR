"""Witness: ``calibration_region: guaranteed_core`` calibrates inside the ladder's core.

An arm that declares ``physics.coil_processing.estimation.calibration_region:
guaranteed_core`` calibrates its conditioning maps from the measured input restricted to
the k-space every mask keeps (``calibration_core``). An estimator box wider than that
core, or a family with no core, is refused at the first batch; this witness refuses it
at audit, on the process and plane shape the config builds, without a model. Both run
``calibration_admission``. A declared core the admission leaves unchecked (an estimator
that reads no box, or a process with no mask ladder) is an ERROR here too, with the
message the runtime raises at the first batch: the runtime admits only ``admitted``.
An arm whose maps read the input's full ACS box (``full_input_acs`` or no region
declared; owner decision 2026-11-20) gets an INFO notice that never changes the exit code.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    _matrix,
    build_process_from_config,
    subject_settings,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = [
    "calibration_core_admission",
    "calibration_core_defects",
    "coil_maps_calibrate_inside_the_core",
    "read_guaranteed_core",
    "unchecked_declared_core",
]

_CATEGORY = "physics"
_NAME = "coil_maps_calibrate_inside_the_core"
_KEYS = (
    "physics.coil_processing.estimation.calibration_region",
    "physics.coil_processing.estimation.acs_size",
    "physics.coil_processing.estimation.acs_rows",
    "undersampling.min_center_fraction",
    "undersampling.acceleration_type",
)
_FIX = (
    "Lower physics.coil_processing.estimation.acs_size or acs_rows to the size the message names, "
    "or use a mask family with a guaranteed core (density_nested, random)."
)


def read_guaranteed_core(doc: dict, settings: Any | None = None) -> Any:
    """The ladder's guaranteed core on the process and plane shape this config builds."""
    from spectramr.infrastructure.physics.calibration_core import CoreReading, read_core

    try:
        process = build_process_from_config(doc, settings)
    except (KeyError, TypeError, ValueError) as exc:
        # A check that cannot compute must not pass: the arm asked for the core, so say why it is unknown.
        return CoreReading(
            "unbuildable",
            f"cannot verify the guaranteed_core calibration box: the mask process does not build "
            f"({type(exc).__name__}: {exc}).",
        )
    return read_core(process, _matrix(doc), "cpu")[0]


def calibration_core_admission(doc: dict, settings: Any | None = None) -> tuple[Any, str | None]:
    """``(admission, notice)``: the audit's decision on this arm, and its INFO notice or None.

    The notice is the historical-region one; a declared core left unchecked carries its
    reason on the admission, which :func:`unchecked_declared_core` reads.
    """
    from spectramr.infrastructure.physics.calibration_core import (
        NOT_CHECKED,
        calibration_admission,
        calibration_rows,
        declared_calibration_region,
        effective_estimation,
        historical_region_notice,
    )
    from spectramr.models.diffusion.reverse_path import takes_coil_maps

    takes_maps = takes_coil_maps((doc.get("model") or {}).get("model_type"))
    region = declared_calibration_region(doc)
    admission = calibration_admission(
        takes_maps,
        region,
        lambda: effective_estimation(doc)[:2],
        lambda: read_guaranteed_core(doc, settings),
        calibration_rows(doc),
    )
    if admission.outcome != NOT_CHECKED or not takes_maps or unchecked_declared_core(admission):
        return admission, None
    method, acs, _ = effective_estimation(doc)
    return admission, historical_region_notice(region, method, acs)


def unchecked_declared_core(admission: Any) -> bool:
    """A declared ``guaranteed_core`` the admission could not check: the runtime refuses it.

    ``calibration_admission`` gives a ``not_checked`` outcome a reason exactly on that route
    (a boxless estimator, or no mask ladder); the undeclared and historical routes carry none.
    """
    from spectramr.infrastructure.physics.calibration_core import NOT_CHECKED

    return admission.outcome == NOT_CHECKED and admission.reason is not None


def calibration_core_defects(doc: dict, settings: Any | None = None) -> list[str]:
    """Why this arm's coil maps would read k-space outside the guaranteed core; empty if none."""
    from spectramr.infrastructure.physics.calibration_core import REFUSED

    admission, _ = calibration_core_admission(doc, settings)
    return [admission.reason or ""] if admission.outcome == REFUSED else []


def _verdict(passed: bool, message: str, severity: Severity) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=severity,
        category=_CATEGORY,
        stage=Stage.CONSTRUCT,
        tier=Tier.T1,
        yaml_keys=() if passed else _KEYS,
        fix_hint=_FIX if severity == Severity.ERROR else None,
    )


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.CONSTRUCT,
    tiers=(Tier.T1,),
    subjects=(Subject.CONFIG,),
    severity=Severity.ERROR,
    description="A guaranteed_core calibration box lies inside the mask ladder's core",
    fix_hint=_FIX,
)
def coil_maps_calibrate_inside_the_core(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the conditioning maps would calibrate from k-space a top rung drops.

    A declared core left unchecked is an error with the runtime's message. A non-passing
    INFO verdict carries the historical notice: the audit prints it and never counts it.
    """
    from spectramr.infrastructure.physics.calibration_core import REFUSED

    admission, notice = calibration_core_admission(
        subject.raw_config or {}, subject_settings(subject)
    )
    if admission.outcome == REFUSED or unchecked_declared_core(admission):
        return _verdict(False, admission.reason or "", Severity.ERROR)
    if notice is not None:
        return _verdict(False, notice, Severity.INFO)
    return _verdict(
        True, "no guaranteed_core calibration box outside the guaranteed core", Severity.INFO
    )
