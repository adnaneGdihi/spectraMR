"""``normalization.center_fraction_read_by_scale_domain``: red on an explicit fraction
under the ``image`` scale domain, green when defaulted or read."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.validation.witness.checks.scale_domain_knob_checks import (
    center_fraction_read_by_scale_domain,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Subject,
    get_witness_registry,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

_COHORT = {"dataset_type": "m4raw"}
_MODEL = {"model_type": "kspace_cold_diffusion"}
_DECLARED = {"cohort": "kspace_filling"}


def _ci(processing: dict, *, data=None, model=None, **flat) -> WitnessSubject:
    doc = {
        "data": {**(_COHORT if data is None else data), "processing": processing, **flat},
        "model": _MODEL if model is None else model,
    }
    if model is None:
        doc["workflow"] = _DECLARED
    return WitnessSubject.for_ci(None, doc)


def _audit(domain: str, fields_set: set[str]) -> WitnessSubject:
    """An audit subject whose raw dict carries the default, as ``model_dump`` does."""
    processing = SimpleNamespace(
        kspace_scale_domain=domain,
        log_scaling_center_fraction=0.25,
        model_fields_set=fields_set,
    )
    settings = SimpleNamespace(
        data=SimpleNamespace(processing=processing, dataset_type="m4raw"),
        model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        workflow=SimpleNamespace(cohort=SimpleNamespace(value="kspace_filling")),
        model_dump=lambda mode: {
            "data": {
                "processing": {"kspace_scale_domain": domain, "log_scaling_center_fraction": 0.25}
            }
        },
    )
    return WitnessSubject.for_audit(None, settings)


def test_registered_at_warning_so_strict_audit_fails_on_it():
    witness = get_witness_registry().get("normalization.center_fraction_read_by_scale_domain")
    assert witness is not None
    assert witness.severity is Severity.WARNING
    assert witness.subjects == frozenset({Subject.CONFIG})


def test_explicit_fraction_under_image_is_flagged():
    verdict = center_fraction_read_by_scale_domain(
        _ci({"kspace_scale_domain": "image", "log_scaling_center_fraction": 0.25})
    )
    assert not verdict.passed
    assert verdict.severity is Severity.WARNING
    assert "never reads it" in verdict.message


def test_flat_legacy_spelling_is_flagged_too():
    verdict = center_fraction_read_by_scale_domain(
        _ci({"kspace_scale_domain": "image"}, log_scaling_center_fraction=0.1)
    )
    assert not verdict.passed


def test_image_without_the_fraction_passes():
    assert center_fraction_read_by_scale_domain(_ci({"kspace_scale_domain": "image"})).passed


@pytest.mark.parametrize("domain", ["kspace", "acs", "acs_window"])
def test_domains_that_read_the_fraction_pass(domain):
    verdict = center_fraction_read_by_scale_domain(
        _ci({"kspace_scale_domain": domain, "log_scaling_center_fraction": 0.02})
    )
    assert verdict.passed


def test_audit_reads_explicitness_from_fields_set_not_the_dump():
    """The dump carries the default; only ``model_fields_set`` says the arm wrote it."""
    defaulted = _audit("image", {"kspace_scale_domain"})
    explicit = _audit("image", {"kspace_scale_domain", "log_scaling_center_fraction"})
    assert center_fraction_read_by_scale_domain(defaulted).passed
    assert not center_fraction_read_by_scale_domain(explicit).passed


_PAIR = {"kspace_scale_domain": "image", "log_scaling_center_fraction": 0.25}


@pytest.mark.parametrize(
    ("data", "model"),
    [(None, {"model_type": "unet"}), ({}, {})],
)
def test_an_arm_outside_the_cohort_gets_no_finding(data, model):
    assert center_fraction_read_by_scale_domain(_ci(dict(_PAIR), data=data, model=model)).passed


def test_a_cohort_arm_gets_the_finding():
    assert not center_fraction_read_by_scale_domain(_ci(dict(_PAIR))).passed


def test_a_fastmri_cohort_arm_gets_the_finding():
    assert not center_fraction_read_by_scale_domain(
        _ci(dict(_PAIR), data={"dataset_type": "kspace"})
    ).passed
