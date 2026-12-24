"""Witness: ``log_scaling_center_fraction`` is declared where the scale domain never reads it.

``data.processing.kspace_scale_domain: image`` measures the scale on the coil-RSS
image of the whole k-space (``normalization._image_scale``); the centre fraction is
read only by the ``kspace`` (with log scaling), ``acs`` and ``acs_window`` domains.
An arm that declares the fraction under ``image`` advertises a knob nothing reads
(non-negotiable 8). A defaulted fraction is not a declaration, so only an explicit
one is flagged.

Scoped to the k-space filling cohort (``cohort_scope.is_kspace_filling_cohort``),
whose migration (P20) removes the key; every other arm is unchecked until a
follow-up widens it corpus-wide. WARNING, not a load-time raise, so strict
``spectramr audit`` exits 2 on it meanwhile.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["center_fraction_read_by_scale_domain"]

_NAME = "normalization.center_fraction_read_by_scale_domain"
_CATEGORY = "dead_knob"
_FRACTION = "log_scaling_center_fraction"
_DOMAIN = "kspace_scale_domain"
_KEYS = (f"data.processing.{_DOMAIN}", f"data.processing.{_FRACTION}")
#: Scale domains that never read the centre fraction.
_IGNORING_DOMAINS = frozenset({"image"})


def _verdict(passed: bool, message: str) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=Severity.INFO if passed else Severity.WARNING,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=_KEYS,
    )


def _in_cohort(subject: WitnessSubject) -> bool:
    if subject.provides(frozenset({Subject.SETTINGS})):
        return is_kspace_filling_cohort(subject.settings)
    return is_kspace_filling_cohort(subject.raw_config)


def _declared(subject: WitnessSubject) -> tuple[str, bool]:
    """``(scale domain, whether the fraction was written by the arm)``.

    The audit subject's raw dict is a ``model_dump`` that carries every default, so
    an explicit declaration is read from the resolved block's ``model_fields_set``.
    The CI walk has only the YAML, where presence is declaration; the flat
    pre-decomposition spelling on ``data`` counts too.
    """
    if subject.provides(frozenset({Subject.SETTINGS})):
        processing = subject.settings.data.processing
        return str(processing.kspace_scale_domain), _FRACTION in processing.model_fields_set
    data: dict[str, Any] = subject.raw_config.get("data") or {}
    processing = data.get("processing") or {}
    domain = processing.get(_DOMAIN, data.get(_DOMAIN, "kspace"))
    return str(domain), _FRACTION in processing or _FRACTION in data


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.CONFIG,),
    severity=Severity.WARNING,
    description="log_scaling_center_fraction is declared only under a scale domain that reads it",
    fix_hint=(
        "Delete data.processing.log_scaling_center_fraction from this arm: "
        "kspace_scale_domain 'image' measures the scale over the whole image and never "
        "reads it. Use 'acs' or 'acs_window' if a calibration band was intended."
    ),
)
def center_fraction_read_by_scale_domain(subject: WitnessSubject) -> WitnessVerdict:
    """Warn when a cohort arm declares the fraction under a domain that ignores it."""
    if not _in_cohort(subject):
        return _verdict(True, "not a k-space filling arm; outside this check's scope")
    domain, declared = _declared(subject)
    if domain not in _IGNORING_DOMAINS:
        return _verdict(True, f"kspace_scale_domain {domain!r} reads {_FRACTION} or it is unset")
    if not declared:
        return _verdict(True, f"{_FRACTION} is not declared; the 'image' domain needs none")
    return _verdict(
        False,
        f"data.processing.{_FRACTION} is declared, but kspace_scale_domain 'image' never "
        "reads it (it scales by the whole coil-RSS image); the knob is inert.",
    )
