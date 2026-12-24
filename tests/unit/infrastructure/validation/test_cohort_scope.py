"""``is_kspace_filling_cohort``: membership by the declared ``workflow.cohort``, on settings or a dict."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import Cohort
from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort


def _doc(dataset_type="m4raw", model_type="kspace_cold_diffusion", cohort="kspace_filling") -> dict:
    doc = {"data": {"dataset_type": dataset_type}, "model": {"model_type": model_type}}
    if cohort is not None:
        doc["workflow"] = {"regime": "mri_structural", "cohort": cohort}
    return doc


@pytest.mark.parametrize("dataset_type", ["m4raw", "kspace", "nifti_paired", None])
def test_the_declaration_makes_a_member_whatever_the_dataset(dataset_type) -> None:
    assert is_kspace_filling_cohort(_doc(dataset_type=dataset_type))


@pytest.mark.parametrize("dataset_type", ["m4raw", "kspace", "nifti_paired"])
def test_a_kspace_cold_diffusion_arm_without_the_declaration_is_not_a_member(dataset_type) -> None:
    assert not is_kspace_filling_cohort(_doc(dataset_type=dataset_type, cohort=None))


@pytest.mark.parametrize(
    "doc",
    [
        _doc(cohort=None),
        _doc(cohort="other"),
        _doc(cohort="KSPACE_FILLING"),
        {
            "model": {"model_type": "kspace_cold_diffusion"},
            "workflow": {"regime": "mri_structural"},
        },
        {"model": {"model_type": "kspace_cold_diffusion"}, "workflow": None},
        {"model": {"model_type": "kspace_cold_diffusion"}},
        {},
    ],
)
def test_a_missing_or_other_declaration_is_not_a_member(doc) -> None:
    assert not is_kspace_filling_cohort(doc)


def test_resolved_settings_and_enum_values_are_read() -> None:
    settings = SimpleNamespace(
        data=SimpleNamespace(dataset_type=SimpleNamespace(value="m4raw")),
        model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        workflow=SimpleNamespace(cohort=Cohort.KSPACE_FILLING),
    )
    assert is_kspace_filling_cohort(settings)
    assert is_kspace_filling_cohort(_doc())


def test_settings_without_the_declaration_are_not_a_member() -> None:
    settings = SimpleNamespace(
        model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        workflow=SimpleNamespace(cohort=None),
    )
    assert not is_kspace_filling_cohort(settings)
    assert not is_kspace_filling_cohort(SimpleNamespace(model=settings.model, workflow=None))


def test_an_undeclared_kspace_cold_diffusion_arm_on_another_dataset_meets_no_cohort_rule() -> None:
    """Regression: the model type alone used to admit the arm to every cohort refusal."""
    from spectramr.infrastructure.physics.rung_measurable_calibration import cohort_region_defect
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        cohort_metric_refusal,
    )

    doc = _doc(dataset_type="nifti_paired", cohort=None)
    doc["physics"] = {"coil_processing": {"estimation": {"calibration_region": "full_input_acs"}}}
    doc["metrics"] = {"compute": ["psnr", "kspace_error"]}
    assert cohort_region_defect(doc) is None
    assert cohort_metric_refusal(doc) is None
