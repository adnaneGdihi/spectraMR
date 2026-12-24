"""The score of a reconstruction off the grid, and the pass that produces it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.noncartesian_recon_strategy import scale_fitted
from tests.unit.data._noncartesian_slice import COILS, SIZE, write_slices
from tests.unit.data.plane_spec.test_noncartesian_options import ARM
from tests.unit.infrastructure.training.strategies.test_phase_contrast_recon_strategy import (
    _environment,
)


def test_the_score_ignores_the_scale_and_reports_it() -> None:
    reference = torch.rand(2, 1, 8, 8) + 0.1
    image, target, factor = scale_fitted(
        reference * torch.tensor([4.0, 0.5])[:, None, None, None], reference
    )
    assert torch.allclose(image, target) and torch.allclose(factor, torch.tensor([0.25, 2.0]))
    assert torch.allclose(target.amax((1, 2, 3)), torch.ones(2))


def test_the_fit_is_least_squares_and_leaves_an_error_of_shape() -> None:
    reference, image = torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8)
    fitted, target, _ = scale_fitted(image, reference)
    assert abs(float(((fitted - target) * fitted).sum())) < 1e-4
    error = (fitted - target).square().sum()
    for other in (0.95, 1.05):
        assert (fitted * other - target).square().sum() > error


def test_an_image_of_another_size_raises_and_a_zero_image_scores_one() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        scale_fitted(torch.ones(1, 1, 8, 8), torch.ones(1, 1, 10, 10))
    image, target, _ = scale_fitted(torch.zeros(1, 1, 8, 8), torch.ones(1, 1, 8, 8))
    assert torch.equal(image, torch.zeros_like(image)) and torch.equal(
        target, torch.ones_like(target)
    )


def _pass(tmp_path, **model) -> dict:
    """The validation pass of the shipped arm on small slices with exact samples."""
    from spectramr.pipelines.training.validation.run import _run_validation

    arm = yaml.safe_load(Path(ARM).read_text())
    arm["model"] = {**arm["model"], "in_channels": 2 * COILS, **model}
    arm["training"] |= {"device": "cpu", "output_dir": str(tmp_path / "out")}
    arm["data"]["staging"] = {"mode": "off"}
    manifest = write_slices(tmp_path / "in")
    arm["data"]["source"] = {"root": str(tmp_path / "in"), "index_path": str(manifest)}
    arm["data"]["sampling"]["patch_size"] = [SIZE, SIZE]
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    settings = TrainingSettings.from_yaml(str(path))
    env, strategy = _environment(settings)
    pipeline = SimpleNamespace(
        config=settings,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    return _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "gridding"},
        {"method": "cg_sense_nufft", "solver_params": {"mu": 1e-4}},
        {"method": "gridding", "density_weights": True, "solver_params": {"density": "given"}},
    ],
)
def test_an_arm_scores_every_slice_from_config_to_metric(tmp_path, kwargs) -> None:
    metrics = _pass(tmp_path, model_kwargs=kwargs)
    assert metrics["val_batches_attempted"] == 2 and metrics["val_batches_failed"] == 0
    assert metrics["val_nmse"] < 0.05
    assert metrics["val_nmse"] == pytest.approx(metrics["val_loss"], rel=1e-3)
    if kwargs["method"] != "gridding":
        assert metrics["val_image_scale"] == pytest.approx(1.0, abs=0.03)


def test_planted_a_wrong_coil_count_fails_the_pass(tmp_path) -> None:
    with pytest.raises(Exception, match="in_channels is 6"):
        _pass(tmp_path, in_channels=6)
