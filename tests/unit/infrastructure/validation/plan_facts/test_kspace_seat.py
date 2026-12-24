"""The seat fact: read through the generator's own seat inputs, and only for k-space cold diffusion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from spectramr.infrastructure.validation.plan_facts.kspace_seat import seat_fact

C0 = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
)


def test_an_arm_without_the_generator_has_no_seat_fact() -> None:
    assert seat_fact(SimpleNamespace(model=SimpleNamespace(model_type="unet"))) is None


def test_an_unreadable_arm_records_the_error_never_a_plan() -> None:
    fact = seat_fact(SimpleNamespace(model=SimpleNamespace(model_type="kspace_cold_diffusion")))
    assert fact is not None and fact.error and fact.seats is None


def test_c0_opens_the_network_log1p_seat() -> None:
    from spectramr.config.settings import TrainingSettings

    fact = seat_fact(TrainingSettings.from_yaml(C0))
    assert fact is not None and fact.error is None
    assert fact.seats == ("log1p",) and fact.log_compress and fact.pure and not fact.refusal
