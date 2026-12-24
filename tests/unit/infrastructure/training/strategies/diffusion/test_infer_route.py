"""Which diffusion arms ``infer`` serves, and the facts it reads off the settings object."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
EXP59 = "experiments/inprogress/diffusion/experiment_59_pixel_ddpm_baseline.yaml"
EXP88 = "experiments/inprogress/diffusion/experiment_88_stable_diffusion_medical_adapter.yaml"


def _settings(arm: str):
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(str(ROOT / arm))


def _blocker(settings) -> str | None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    return TrainingStrategyFactory().get_strategy_class(settings).standalone_infer_blocker(settings)


EXP03 = "experiments/inprogress/10_paradigms/exp_03_score_based_diffusion.yaml"


@pytest.mark.parametrize(("arm", "x0"), [(EXP59, True), (EXP88, False), (EXP03, False)])
def test_a_conditioned_pixel_arm_is_served_with_the_objective_it_declared(arm, x0) -> None:
    """exp_59 declares no prediction_type (x0); a dumped dict would read the epsilon default."""
    from spectramr.infrastructure.training.strategies.diffusion.infer_route import (
        pixel_chain_request,
    )

    settings = _settings(arm)
    assert _blocker(settings) is None
    request = pixel_chain_request(settings)
    assert request.x0_prediction is x0
    assert (request.horizon, request.out_channels) == (1000, 1)


@pytest.mark.parametrize(
    ("arm", "branch"),
    [
        ("experiments/inprogress/diffusion/baseline_m4raw_ddpm.yaml", "unconditioned"),
        ("experiments/inprogress/diffusion/exp_edm_baseline.yaml", "its own EDMTraining"),
        ("experiments/inprogress/multi_contrast/exp_latent_diffusion_residual.yaml", "latent"),
        (
            "experiments/inprogress/diffusion/experiment_72_score_based_diffusion_sde.yaml",
            "score-SDE",
        ),
    ],
)
def test_an_arm_whose_validation_is_not_the_conditioned_chain_is_refused(arm, branch) -> None:
    reason = _blocker(_settings(arm))
    assert reason is not None and branch in reason and "owner decision" in reason
