"""Witness: a k-space filling arm calibrates validation coil maps from rung-measurable bins.

Validation and test calibrate the conditioning maps from the input before the rung mask.
Under ``full_input_acs`` (also the default when no region is declared) the estimator reads
the input's centred ACS box, which a high rung does not measure, so the score at that rung
is conditioned on k-space it never acquired. On the cohort only ``guaranteed_core`` is
admitted. Kept apart from ``coil_maps_calibrate_inside_the_core``, whose decision is bound
to the owner-signed ``construct/calibration_region`` law set; the runtime raises the same
reason (``rung_measurable_calibration.require_rung_measurable_maps``).
"""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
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

__all__ = ["cohort_maps_read_rung_measurable_bins"]

_NAME = "cohort_maps_read_rung_measurable_bins"
_CATEGORY = "physics"
_KEYS = ("physics.coil_processing.estimation.calibration_region",)
_FIX = "Declare physics.coil_processing.estimation.calibration_region: guaranteed_core."


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.CONSTRUCT,
    tiers=(Tier.T1,),
    subjects=(Subject.CONFIG,),
    severity=Severity.ERROR,
    description="k-space cold-diffusion arms calibrate validation coil maps from the guaranteed core",
    fix_hint=_FIX,
)
def cohort_maps_read_rung_measurable_bins(subject: WitnessSubject) -> WitnessVerdict:
    """Error when a cohort arm's validation maps would read bins a rung did not measure."""
    from spectramr.infrastructure.physics.rung_measurable_calibration import (
        cohort_region_defect,
    )

    settings = subject_settings(subject)
    defect = cohort_region_defect(settings if settings is not None else subject.raw_config or {})
    return WitnessVerdict(
        witness_name=_NAME,
        passed=defect is None,
        message=defect or "validation coil maps read rung-measurable bins only",
        severity=Severity.ERROR if defect else Severity.INFO,
        category=_CATEGORY,
        stage=Stage.CONSTRUCT,
        tier=Tier.T1,
        yaml_keys=() if defect is None else _KEYS,
        fix_hint=_FIX if defect else None,
    )
