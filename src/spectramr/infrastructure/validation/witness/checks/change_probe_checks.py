"""The change metrics have their probe, and the probe has a metric that reads it.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
)
from spectramr.infrastructure.validation.witness.checks.undersampling_checks import (
    _resolve_strategy,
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

__all__ = ["change_probe_defect", "change_probe_is_supplied"]

_CATEGORY = "dead_knob"
_NAME = "change_probe_is_supplied"
_CLASS_IDS = ("dead_knob.change_probe",)
_KEY = "validation.scoring.change_probe"


def change_probe_defect(settings: Any) -> str | None:
    """Why this arm's change metrics cannot run, or its probe is unread; None when consistent."""
    from spectramr.core.metrics.change_sensitivity import CHANGE_RULES, PAIR_METRICS
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        scoring_compute_names,
    )
    from spectramr.infrastructure.training.utils.kspace_view import log_scaling_enabled

    scoring = getattr(settings.validation, "scoring", None)
    probe = getattr(scoring, "change_probe", None)
    names = set(scoring_compute_names(getattr(scoring, "compute", None)) or []) & set(CHANGE_RULES)
    if not names:
        return (
            f"{_KEY} is set and no change metric is in validation.scoring.compute"
            if probe
            else None
        )
    if probe is None:
        return f"{sorted(names)} are scored and {_KEY} is not set"
    data, pair = settings.data, sorted(names & PAIR_METRICS)
    reads_context = getattr(
        _resolve_strategy(settings), "validation_reads_context_measurement", False
    )
    if settings.model.input_type != "kspace" and reads_context is not True:
        return f"the change is injected in k-space and model.input_type is {settings.model.input_type!r}"
    for flag in ("emit_alternate_input", "emit_heldout_repetitions"):
        if not getattr(data, flag):
            return f"the probe needs three repetitions of a slice and data.{flag} is off"
    if log_scaling_enabled(settings):
        return "the change is linear in k-space and the arm log-compresses its k-space"
    if pair and probe.pair_difference is None:
        return f"{pair} are scored and {_KEY}.pair_difference is not set"
    if pair and not data.coil_maps_root:
        return f"{pair} solve for the change with coil maps and data.coil_maps_root is not set"
    if probe.pair_difference is not None and not pair:
        return f"{_KEY}.pair_difference is set and no pair metric is scored"
    return None


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="The change metrics and their probe are declared together, with their data",
    fix_hint=(
        f"Declare {_KEY}, data.emit_alternate_input and data.emit_heldout_repetitions with the "
        "change metrics, on a k-space-input arm without log compression; or drop both."
    ),
)
def change_probe_is_supplied(subject: WitnessSubject) -> WitnessVerdict:
    """Error on a change metric without its probe or data, and on a probe nothing reads."""
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=change_probe_defect(subject.settings),
        message="the change metrics have their probe, or neither is declared",
        yaml_keys=(_KEY,),
    )
