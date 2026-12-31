"""The segmentation step on a tiny network and a synthetic label map."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from spectramr.core.metrics.heart_function_scores import HEART_SCORES
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import segmentation_strategy as strategy_module
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.segmentation_strategy import (
    SegmentationStrategy,
)
from spectramr.models.losses.registry import create_loss
from tests.utils.weight_table_stub import weight_table


class _Weighted(SegmentationStrategy):
    _weight_table = None


@pytest.fixture(autouse=True)
def _unit_weights(monkeypatch):
    monkeypatch.setattr(strategy_module, "static_loss_weight", lambda table, name: 1.0)


def _strategy(model: torch.nn.Module, fold: bool = False) -> SegmentationStrategy:
    strategy = _Weighted.__new__(_Weighted)
    strategy.loop_state = LoopState()
    strategy._loss_weight_table = weight_table({})
    strategy.fold_frames = fold
    strategy.env = cast(Any, SimpleNamespace(generator=model))
    strategy.num_classes = 3
    strategy.input_normalization = "none"
    strategy._losses = {n: create_loss(n) for n in ("cross_entropy", "soft_dice_labels")}
    strategy._labels_checked = False
    return strategy


def test_the_step_returns_each_listed_term_and_back_propagates():
    model = torch.nn.Conv2d(1, 3, 1)
    target = torch.randint(0, 3, (2, 1, 8, 8)).float()
    losses = _strategy(model)._compute_losses_impl(torch.rand(2, 1, 8, 8), target, 0)
    assert set(losses) == {"g_total_loss", "cross_entropy", "soft_dice_labels"}
    losses["g_total_loss"].backward()
    assert model.weight.grad is not None
    assert model.weight.grad.abs().sum() > 0


def test_folded_frames_are_images_of_their_own():
    model = torch.nn.Conv2d(1, 3, 1)
    image, target = torch.rand(2, 4, 8, 8), torch.randint(0, 3, (2, 4, 8, 8)).float()
    folded = _strategy(model, fold=True)._compute_losses_impl(image, target, 0)
    plain = _strategy(model)._compute_losses_impl(
        image.reshape(8, 1, 8, 8), target.reshape(8, 1, 8, 8), 0
    )
    assert torch.equal(folded["g_total_loss"], plain["g_total_loss"])


def test_only_a_folding_arm_builds_its_own_input():
    def config(fold):
        return cast(Any, SimpleNamespace(
            training=SimpleNamespace(segmentation=SimpleNamespace(fold_frames=fold)), physics=None
        ))  # fmt: skip

    assert SegmentationStrategy.builds_own_model_input_for(config(True))
    assert not SegmentationStrategy.builds_own_model_input_for(config(False))


def test_a_config_without_the_block_gets_the_answer_of_the_base():
    bare = SimpleNamespace(model=SimpleNamespace(model_type="unet"))
    for config in (bare, SimpleNamespace(training=None), SimpleNamespace(training=SimpleNamespace())):
        base = BaseTrainingStrategy.builds_own_model_input_for(cast(Any, config))
        assert SegmentationStrategy.builds_own_model_input_for(cast(Any, config)) is base is False


def test_validation_scores_the_heart_and_feeds_the_condition_probe(monkeypatch):
    monkeypatch.setattr(strategy_module, "validation_prepared_input", lambda own, image: image)
    strategy = _strategy(torch.nn.Conv2d(1, 5, 1), fold=True)
    strategy.num_classes = 5
    seen: dict[str, Any] = {}
    monkeypatch.setattr(strategy, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(strategy, "_validation_chained_pair", lambda a, b: (a, b), raising=False)
    monkeypatch.setattr(strategy, "_condition_probe", object(), raising=False)
    monkeypatch.setattr(
        strategy, "_observe_condition", lambda *given: seen.update(given=given), raising=False
    )
    batch = {"ejection_fraction": torch.tensor([0.5, 0.5]),
             "fractional_area_change": torch.tensor([0.4, 0.4])}  # fmt: skip
    image, target = torch.rand(2, 6, 8, 8), torch.randint(0, 5, (2, 6, 8, 8)).float()
    got = strategy.validation_step(image, target, batch_data=batch, batch_idx=3)
    assert set(HEART_SCORES) < set(got)
    shares, empty, truth, data, index, maps = seen["given"]
    assert shares.shape == truth.shape == (2, 6 * 4, 8, 8) and not empty.any()
    assert torch.equal(truth.unflatten(1, (6, 4))[:, :, 0], (target == 1).float())
    assert data is batch and index == 3 and maps == {}
    assert set(strategy.validation_step(image, target)) == {"val_loss", "val_dice"}


def test_a_normalised_target_raises_on_the_first_step():
    with pytest.raises(ValueError, match="not a label map"):
        _strategy(torch.nn.Conv2d(1, 3, 1))._compute_losses_impl(
            torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8), 0
        )


def test_a_missing_block_raises(monkeypatch):
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    config = SimpleNamespace(training=SimpleNamespace(segmentation=None))
    monkeypatch.setattr(
        BaseTrainingStrategy,
        "__init__",
        lambda self, *args, **kw: setattr(self, "config", config),
    )
    with pytest.raises(ConfigurationError, match=r"training\.segmentation"):
        SegmentationStrategy(env=cast(Any, object()))
