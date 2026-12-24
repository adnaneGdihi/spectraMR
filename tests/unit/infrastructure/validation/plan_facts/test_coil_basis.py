"""The coil-basis fact is read through the production rules, and only for k-space cold diffusion."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.schemas.coil_basis_rules import FLAGS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.plan_facts.coil_basis import coil_basis_fact

EXPERIMENTS = Path(__file__).resolve().parents[5] / "experiments" / "inprogress"


@pytest.fixture(scope="module")
def coil_agnostic() -> TrainingSettings:
    arm = "kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml"
    return TrainingSettings.from_yaml(EXPERIMENTS / arm)


def test_a_kspace_cold_diffusion_arm_has_the_fact_in_model_order(coil_agnostic) -> None:
    fact = coil_basis_fact(coil_agnostic)
    assert fact is not None and tuple(k for k, _ in fact.flags) == FLAGS
    assert dict(fact.flags) == dict.fromkeys(FLAGS, True) | {"ekf": False}
    assert fact.refusals == () and fact.sources


def test_another_model_type_has_no_fact(coil_agnostic) -> None:
    model = coil_agnostic.model.model_copy(update={"model_type": "standard_unet"})
    assert coil_basis_fact(coil_agnostic.model_copy(update={"model": model})) is None
