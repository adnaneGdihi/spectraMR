"""The pair a network behind solvers trains on, and the metrics of its step."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.data.index.solver_items_record import Reference
from spectramr.infrastructure.training.utils.seated_pair import (
    coil_target_metrics,
    item_loss_pair,
    known_pair,
)


def test_a_voxel_without_a_value_has_no_loss_and_no_gradient() -> None:
    prediction = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    target = torch.tensor([0.0, float("nan"), float("inf")])
    a, b = known_pair(prediction, target)
    (a - b).abs().sum().backward()
    assert prediction.grad.tolist() == [1.0, 0.0, 0.0]  # ty: ignore[missing-union-attribute]


def test_the_valid_of_a_fit_in_front_does_not_mask_the_loss() -> None:
    stated = Reference(output="network", unit="ms")
    outputs = {"network": torch.ones(1, 4, 4), "valid": torch.zeros(4, 4)}
    a, b = item_loss_pair(outputs, torch.zeros(1, 4, 4), stated, None, None, False)
    assert a.shape == (1, 1, 4, 4) and (a - b).abs().sum() == 16


def test_an_image_is_scored_against_all_its_coils() -> None:
    """The generic path would cut the target's channels to the image's two."""
    seen = {}

    def views(prediction, target, config, *, batch_data):
        seen.update(prediction=prediction, target=target)
        return "views"

    strategy = SimpleNamespace(
        _training_metrics_due=lambda config, step: step == 1,
        _metric_transform_views=views,
        _score_training_views=lambda v: {"train_psnr": v},
    )
    config = SimpleNamespace(metrics=None)
    image, coils = torch.ones(1, 2, 4, 4, requires_grad=True), torch.ones(1, 8, 4, 4)
    assert coil_target_metrics(strategy, image, coils, config, 2, None) == {} and not seen
    got = coil_target_metrics(strategy, image, coils, config, 1, None)
    assert got == {"train_psnr": "views"}
    assert seen["target"].shape == (1, 8, 4, 4) and not seen["prediction"].requires_grad
