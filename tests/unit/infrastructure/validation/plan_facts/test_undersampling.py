"""The undersampling fact reads each surface through the resolver the generator runs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from spectramr.infrastructure.validation.plan_facts.undersampling import (
    DISCRETE_KEYS,
    undersampling_fact,
)

C0 = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
)


def test_another_model_has_no_undersampling_fact() -> None:
    assert undersampling_fact(SimpleNamespace(model=SimpleNamespace(model_type="unet"))) is None


def test_the_c0_arm_declares_its_family_on_the_block_and_builds_it() -> None:
    from spectramr.config.settings import TrainingSettings

    fact = undersampling_fact(TrainingSettings.from_yaml(C0))
    assert fact is not None and fact.refusal is None and not fact.errors
    assert [s[0] for s in fact.surfaces] == [*DISCRETE_KEYS, "phase_encode_axis"]
    _, block, kwargs, _, _ = fact.surface("mask_type")
    assert dict(fact.built)["mask_type"] == block == fact.family and kwargs is None
    assert fact.has_core is True


def test_a_point_core_family_has_a_core() -> None:
    """random_cartesian declares a 2-D core, the one guaranteed_core calibration reads."""
    from spectramr.config.settings import TrainingSettings

    arm = C0.with_name("experiment_11_c0_mask_random.yaml")
    fact = undersampling_fact(TrainingSettings.from_yaml(arm))
    assert fact is not None and fact.family == "random_cartesian" and fact.has_core is True
