"""The calibration fact reads the audit's facts and keeps the audit's decision on them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from spectramr.infrastructure.validation.plan_facts.calibration import calibration_fact

C0 = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
)
_E = "physics.coil_processing.estimation."


def _c0(*overrides: str):
    from spectramr.config.overrides import apply_overrides
    from spectramr.config.settings import TrainingSettings

    settings = TrainingSettings.from_yaml(C0)
    return apply_overrides(settings, list(overrides)) if overrides else settings


def test_a_model_without_coil_maps_has_no_calibration_fact() -> None:
    assert calibration_fact(SimpleNamespace(model=SimpleNamespace(model_type="unet"))) is None


def test_c0_reads_its_five_line_core_and_is_admitted() -> None:
    fact = calibration_fact(_c0())
    assert fact is not None and not fact.errors
    assert (fact.region, fact.method, fact.acs_size, fact.outcome) == (
        "guaranteed_core", "power_iter", 5, "admitted"
    )  # fmt: skip
    assert (fact.core.status, fact.core.height, fact.core.side) == ("kept", 256, 5)


def test_the_screen_override_is_not_checked_and_reads_no_core() -> None:
    fact = calibration_fact(_c0(f"{_E}calibration_region=full_input_acs", f"{_E}acs_size=24"))
    assert (fact.region, fact.acs_size, fact.outcome, fact.core) == (
        "full_input_acs", 24, "not_checked", None
    )  # fmt: skip


def test_a_box_wider_than_the_core_is_refused_with_the_audit_reason() -> None:
    fact = calibration_fact(_c0(f"{_E}acs_size=6"))
    assert fact.outcome == "refused" and "acs_size=6" in fact.reason
