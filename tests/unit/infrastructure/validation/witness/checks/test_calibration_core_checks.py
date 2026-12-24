"""Planted violations for ``coil_maps_calibrate_inside_the_core``."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from spectramr.infrastructure.validation.witness.checks import calibration_core_checks as ccc
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[6]
_C0 = _REPO / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"


def _arm(name: str = "experiment_11_c0.yaml") -> dict:
    return yaml.safe_load((_C0.parent / name).read_text())


def _verdict(doc: dict):
    return ccc.coil_maps_calibrate_inside_the_core(WitnessSubject.for_ci("arm.yaml", doc))


def _core(doc: dict, acs: int | None = None, region: str = "guaranteed_core") -> dict:
    """``doc`` with ``region`` declared and, if given, ``acs_size`` planted."""
    planted = copy.deepcopy(doc)
    estimation = planted["physics"]["coil_processing"]["estimation"]
    estimation["calibration_region"] = region
    if acs is not None:
        estimation["acs_size"] = acs
    return planted


def test_planted_screen_box_on_the_guaranteed_core_is_refused() -> None:
    """The screen's acs_size 24 against a 5-line core at 256 lines."""
    verdict = _verdict(_core(_arm(), acs=24))
    assert verdict.passed is False
    assert "acs_size=24" in verdict.message and "centred 5x5 box at 256x256" in verdict.message


def test_planted_one_line_over_the_core_is_refused() -> None:
    assert _verdict(_core(_arm(), acs=6)).passed is False


@pytest.mark.parametrize("name", ["experiment_11_c0.yaml", "experiment_11_c0_mask_random.yaml"])
def test_the_committed_arms_pass(name: str) -> None:
    doc = _arm(name)
    assert (
        doc["physics"]["coil_processing"]["estimation"]["calibration_region"] == "guaranteed_core"
    )
    verdict = _verdict(doc)
    assert verdict.passed is True, verdict.message


def _strict_exit(verdict) -> int:
    from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code
    from spectramr.infrastructure.validation.witness.checks.legacy_adapters import (
        verdict_to_health_result,
    )

    report = HealthCheckReport(results=[verdict_to_health_result(verdict)])
    return audit_exit_code(report, strict=True)


def _lenient_exit(verdict) -> int:
    from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code
    from spectramr.infrastructure.validation.witness.checks.legacy_adapters import (
        verdict_to_health_result,
    )

    report = HealthCheckReport(results=[verdict_to_health_result(verdict)])
    return audit_exit_code(report, strict=False)


@pytest.mark.parametrize("region", ["full_input_acs", None], ids=["full_input_acs", "undeclared"])
def test_planted_a_historical_region_gets_an_info_notice_and_strict_exit_0(region) -> None:
    """Owner decision 2026-11-20: never refused, always told; the notice never moves the exit code."""
    doc = _core(_arm(), acs=24, region=region)
    if region is None:
        del doc["physics"]["coil_processing"]["estimation"]["calibration_region"]
    verdict = _verdict(doc)
    assert (verdict.passed, verdict.severity) == (False, "info")
    assert f"calibration_region is {region or 'undeclared'}" in verdict.message
    assert "centred 24 box" in verdict.message and verdict.fix_hint is None
    assert _strict_exit(verdict) == 0


def test_a_refusal_is_an_error_that_strict_audit_rejects() -> None:
    verdict = _verdict(_core(_arm(), acs=24))
    assert verdict.severity == "error" and _strict_exit(verdict) == 2


def test_planted_an_unchecked_core_is_refused_with_the_runtime_message() -> None:
    """rss reads no box: the audit refuses (exit 2) with the message the runtime raises."""
    import torch

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.physics.calibration_core import estimate_conditioning_smaps

    doc = _core(_arm())
    doc["physics"]["coil_processing"]["estimation"]["method"] = "rss"
    verdict = _verdict(doc)
    assert (verdict.passed, verdict.severity) == (False, "error")
    assert "rss estimator reads no centred box" in verdict.message
    assert _strict_exit(verdict) == 2 and _lenient_exit(verdict) == 2
    with pytest.raises(ConfigurationError) as raised:
        estimate_conditioning_smaps(
            torch.randn(1, 8, 32, 32), process=None, config=doc, log_scaled=False
        )
    assert str(raised.value) == verdict.message


def test_planted_a_declared_core_without_a_mask_ladder_is_refused() -> None:
    """A Rician-noise forward process has no ladder: the declared core cannot be checked."""
    rician = _REPO / "experiments/inprogress/pillars/exp_pillar_02_rician_cold_diffusion.yaml"
    doc = yaml.safe_load(rician.read_text())
    estimation = doc["physics"]["coil_processing"].setdefault("estimation", {})
    estimation.update(calibration_region="guaranteed_core", method="power_iter", acs_size=24)
    admission, notice = ccc.calibration_core_admission(doc)
    assert (admission.outcome, notice) == ("not_checked", None)
    assert ccc.unchecked_declared_core(admission)
    verdict = _verdict(doc)
    assert (verdict.passed, verdict.severity) == (False, "error")
    assert "no mask ladder" in verdict.message and verdict.message == admission.reason
    assert _strict_exit(verdict) == 2


def test_an_unchecked_core_is_not_a_defect_the_proven_model_refuses() -> None:
    """``calibration_core_defects`` mirrors the admission's refused route only (Bend model)."""
    doc = _core(_arm())
    doc["physics"]["coil_processing"]["estimation"]["method"] = "rss"
    assert ccc.calibration_core_defects(doc) == []


def test_planted_an_unknown_region_is_refused() -> None:
    verdict = _verdict(_core(_arm(), region="core"))
    assert verdict.passed is False and "calibration_region='core'" in verdict.message


def test_planted_a_family_without_a_core_is_refused() -> None:
    doc = _core(_arm(), acs=5)
    doc["undersampling"]["acceleration_type"] = "poisson_disk"
    verdict = _verdict(doc)
    assert verdict.passed is False and "declares no guaranteed ACS core" in verdict.message


def test_a_model_without_coil_maps_is_not_checked() -> None:
    doc = _core(_arm(), acs=24)
    doc["model"]["model_type"] = "unet"
    assert ccc.calibration_core_defects(doc) == []


def test_planted_an_unresolvable_mask_cannot_pass() -> None:
    """The arm asked for the core and the core cannot be computed: refused, not passed."""
    doc = _core(_arm(), acs=24)
    del doc["data"]["acquisition"]
    verdict = _verdict(doc)
    assert verdict.passed is False and "cannot verify" in verdict.message


def test_planted_a_mask_the_schema_rejects_cannot_pass() -> None:
    doc = _core(_arm(), acs=5)
    doc["undersampling"]["min_center_fraction"] = "wide"
    verdict = _verdict(doc)
    assert verdict.passed is False and "cannot verify" in verdict.message


def test_planted_a_line_family_without_a_line_axis_is_refused() -> None:
    doc = _core(_arm(), acs=5)
    doc["undersampling"]["mask_direction"] = None
    assert ccc.read_guaranteed_core(doc).status == "no_axis"
    assert _verdict(doc).passed is False


def test_the_core_reading_of_c0_is_its_five_line_box() -> None:
    reading = ccc.read_guaranteed_core(_arm())
    assert (reading.status, reading.height, reading.width, reading.side) == ("kept", 256, 256, 5)
