"""Admission check of the U8 hallucination hook (SPEC-LIFECYCLE-001 U8)."""

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.evaluation_protocol import HALLUCINATION_METRICS
from spectramr.config.schemas.validator_registry import _declared_metric_names
from spectramr.domain.exceptions import ConfigurationError


def refuse_arm_without_hallucination_metric(arm: Mapping[str, Any]) -> None:
    """Raise ``ConfigurationError`` when an enabled arm computes neither ``nse_hall`` nor ``eta_null``.

    ``arm`` is the arm's raw YAML mapping. Cost class: host-side once per arm at admission.
    """
    metrics = arm.get("metrics")
    declared = _declared_metric_names(metrics if isinstance(metrics, Mapping) else {})
    if HALLUCINATION_METRICS.isdisjoint(declared):
        raise ConfigurationError(
            f"arm {arm.get('name', '<unnamed>')!r} computes none of {sorted(HALLUCINATION_METRICS)}; "
            "a protocol arm must report a hallucination metric (U8)."
        )
