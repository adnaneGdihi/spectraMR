"""The train-time inference-only-operator refusal fires for M4Raw-cohort arms only (no model built)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

pytestmark = pytest.mark.unit


def _strategy(dataset_type: str, operators: frozenset[str]) -> SimpleNamespace:
    config = {
        "data": {"dataset_type": dataset_type},
        "model": {"model_type": "kspace_cold_diffusion"},
    }
    # Cohort membership is the declared workflow.cohort, not the dataset.
    if dataset_type == "m4raw":
        config["workflow"] = {"cohort": "kspace_filling"}
    gen =SimpleNamespace(inference_only_operators=lambda: operators)
    return SimpleNamespace(env=SimpleNamespace(config=config), config=config, generator_model=gen)


def test_a_cohort_arm_with_an_inference_only_operator_refuses() -> None:
    stub = _strategy("m4raw", frozenset({"decay_envelope"}))
    with pytest.raises(ValueError, match="decay_envelope"):
        DiffusionTrainingStrategy._refuse_untrained_operators(stub)


def test_a_cohort_arm_without_one_trains() -> None:
    DiffusionTrainingStrategy._refuse_untrained_operators(_strategy("m4raw", frozenset()))


@pytest.mark.parametrize("dataset_type", ["fastmri", "ulf_paired"])
def test_an_arm_outside_the_cohort_behaves_as_before(dataset_type: str) -> None:
    stub = _strategy(dataset_type, frozenset({"decay_envelope", "step_noise"}))
    DiffusionTrainingStrategy._refuse_untrained_operators(stub)
