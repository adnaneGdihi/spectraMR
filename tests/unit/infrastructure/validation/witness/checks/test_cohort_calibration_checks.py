"""Planted violations for ``cohort_maps_read_rung_measurable_bins``: one per route."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from spectramr.infrastructure.validation.witness.checks import cohort_calibration_checks as ccc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[6]
_C0 = _REPO / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"


def _with_region(
    region: str | None, dataset_type: str = "m4raw", model_type: str | None = None
) -> dict:
    doc = copy.deepcopy(yaml.safe_load(_C0.read_text()))
    estimation = doc["physics"]["coil_processing"]["estimation"]
    estimation.pop("calibration_region", None)
    if region is not None:
        estimation["calibration_region"] = region
    doc["data"]["dataset_type"] = dataset_type
    if model_type is not None:
        doc["model"]["model_type"] = model_type
        doc["workflow"].pop("cohort", None)
    return doc


def _verdict(doc: dict):
    return ccc.cohort_maps_read_rung_measurable_bins(WitnessSubject.for_ci("arm.yaml", doc))


@pytest.mark.parametrize("region", ["full_input_acs", None])
def test_planted_cohort_arm_off_the_core_is_refused(region) -> None:
    verdict = _verdict(_with_region(region))
    assert verdict.passed is False and verdict.severity == Severity.ERROR
    assert "calibration_region=full_input_acs" in verdict.message


def test_cohort_arm_on_the_core_passes() -> None:
    assert _verdict(_with_region("guaranteed_core")).passed is True


def test_non_cohort_arm_on_full_input_acs_passes() -> None:
    assert _verdict(_with_region("full_input_acs", model_type="unet")).passed is True


def test_fastmri_cohort_arm_off_the_core_is_refused() -> None:
    assert _verdict(_with_region("full_input_acs", dataset_type="kspace")).passed is False
