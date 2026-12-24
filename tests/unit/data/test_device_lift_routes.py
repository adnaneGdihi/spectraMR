"""Every route that moves batches without ``TrainingBatch.to`` refuses ``half`` before reading one."""

from __future__ import annotations

import types

import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision, require_device_lift_route


@pytest.fixture
def half():
    configure_precision(PrecisionPlan("half"))
    yield
    configure_precision(PrecisionPlan())


def _never(*_a, **_k):
    raise AssertionError("the route ran past its refusal")


def _calibration_equivariance():
    from spectramr.infrastructure.calibration.equivariance_conformal_scoring import score_loader

    score_loader(_never, [None], num_rotations=1, group="c4", seed=0, max_shift_px=0, device="cpu")


def _calibration_phys_residual():
    from spectramr.infrastructure.calibration.phys_residual_calibration import (
        run_phys_residual_calibration,
    )

    run_phys_residual_calibration(
        _never,
        [None],
        alpha=0.1,
        acquisition={},
        contrast_type="t1",
        stratify_by="none",
        calibration_fraction=0.5,
    )


def _calibration_runner():
    from spectramr.infrastructure.calibration.runner import ConformalCalibrationRunner

    ConformalCalibrationRunner.run(object.__new__(ConformalCalibrationRunner), [None])


def _checkpoint_consolidation():
    from spectramr.infrastructure.checkpoint_ops.consolidation_support import score_candidate

    score_candidate(None, [None], forward=_never, metric="psnr", device="cpu", num_batches=None)


def _checkpoint_ood_gate():
    from spectramr.infrastructure.checkpoint_ops.fit_ood_gate import _volume_scores

    _volume_scores(types.SimpleNamespace(model=None, loaders={"calibration": [None]}, device="cpu"))


def _continual_learning():
    from spectramr.models.generators.continual_learning_unet import ContinualLearningUNet

    stub = types.SimpleNamespace(
        eval=lambda: None, generator=types.SimpleNamespace(named_parameters=list)
    )
    ContinualLearningUNet.store_fisher_and_params(stub, [None], "cpu")


def _campaign_ensembles():
    from spectramr.infrastructure.orchestration.campaign_ensembles import run_ensembles

    run_ensembles([], [], [], "unused", [object()], _never, "cpu")


def _campaign_evaluator():
    from spectramr.infrastructure.orchestration.campaign_evaluator import CampaignEvaluator

    evaluator = object.__new__(CampaignEvaluator)
    CampaignEvaluator._run_single_inference(evaluator, "ckpt", "cfg", "manifest", "out")


ROUTES = [
    _calibration_equivariance, _calibration_phys_residual, _calibration_runner,
    _checkpoint_consolidation, _checkpoint_ood_gate, _continual_learning,
    _campaign_ensembles, _campaign_evaluator,
]  # fmt: skip


@pytest.mark.parametrize("route", ROUTES, ids=lambda f: f.__name__.lstrip("_"))
def test_each_bypass_route_refuses_half(half, route) -> None:
    with pytest.raises(RuntimeError, match="served only by training and validation"):
        route()


def test_the_refusal_is_silent_outside_half() -> None:
    for mode in ("single", "double", "header"):
        configure_precision(PrecisionPlan(mode))
        require_device_lift_route("anything")
    configure_precision(PrecisionPlan())
