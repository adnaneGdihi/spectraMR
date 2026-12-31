"""The digital twin's two cycle terms, on the production ``train_step`` generator closure."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.training.cycle_bloch import CycleBlochConfig
from spectramr.infrastructure.training.strategies.cycle_bloch_digital_twin_strategy import (
    CycleBlochDigitalTwinStrategy,
)

from . import test_cycle_bloch_strategy as harness

#: The parent strategy's fixture and helpers.
mock_env, _build, _tissue = harness.mock_env, harness._build, harness._tissue

_SEQUENCES = {
    "T1": {"tr_ms": 500.0, "te_ms": 18.4, "flip_deg": 90.0},
    "T2": {"tr_ms": 5500.0, "te_ms": 128.0, "flip_deg": 90.0},
    "FLAIR": {"tr_ms": 7500.0, "te_ms": 98.0, "ti_ms": 1655.0, "flip_deg": 90.0},
}


def _cfg(**overrides):
    kwargs = {
        "backward_model": "ulf_forward",
        "tissue_field_tesla": 0.3,
        "sequences": _SEQUENCES,
        "image_cycle_weight": 2.0,
        "param_cycle_weight": 0.5,
    }
    kwargs.update(overrides)
    return CycleBlochConfig.model_validate(kwargs)


def _twin(mock_env, cfg):
    mock_env.config.data.multi_contrast.enabled = True
    mock_env.config.data.multi_contrast.contrast_map = {"T1": 0, "T2": 1, "FLAIR": 2}
    mock_env.config.training.cycle_bloch = cfg
    mock_env.config.physics.field_strength = 0.3
    with patch("spectramr.infrastructure.di.di_container.resolve_service") as resolve:
        resolve.return_value = MagicMock()
        return CycleBlochDigitalTwinStrategy(env=mock_env)


def _step(strat, mock_env, contrast=(0, 1), maps=None):
    """Run the generator closure; ``maps`` fixes the two estimator outputs."""
    real_ulf = torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(1))
    mock_env.discriminator.return_value = torch.zeros(2, 1, 2, 2)
    steps = strat.train_step(
        batch={"contrast_idx": torch.tensor(contrast)},
        epoch=0,
        iteration=0,
        input_batch=real_ulf,
        target_batch=real_ulf,
    )
    if maps is None:
        return steps[0]["closure"]()
    strat._get_estimator(real_ulf)
    with patch.object(strat.estimator, "forward", side_effect=maps):
        return steps[0]["closure"]()


def _maps():
    return torch.cat(_tissue(), dim=1)


def test_the_train_step_logs_both_terms_and_adds_them_to_loss_g(mock_env):
    strat = _twin(mock_env, _cfg())
    mock_env.generator.return_value = torch.rand(2, 1, 8, 8)
    again = _maps() * torch.tensor([1.1, 1.2, 0.9]).reshape(1, 3, 1, 1)
    loss_g = _step(strat, mock_env, maps=[_maps(), again])
    m = strat.get_last_metrics()
    assert m["loss_image_cycle"] > 0 and m["loss_param_cycle"] > 0
    # The critic outputs 0, so the LSGAN generator term is (0 - 1)^2 = 1.
    expected = (
        strat.lambda_adv
        + strat.lambda_cycle * m["loss_cycle"]
        + m["loss_image_cycle"]
        + m["loss_param_cycle"]
    )
    torch.testing.assert_close(loss_g.detach(), expected)
    torch.testing.assert_close(m["loss_g"], expected)
    back = strat._render_maps(again, torch.tensor([0, 1]))
    measured = torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(m["loss_image_cycle"], 2.0 * (back - measured).abs().mean())
    assert strat.cycle_bloch_provenance["image_cycle_weight"] == 2.0
    assert strat.cycle_bloch_provenance["param_cycle_weight"] == 0.5


def test_the_back_render_uses_the_samples_contrast(mock_env):
    strat = _twin(mock_env, _cfg())
    mock_env.generator.return_value = torch.rand(2, 1, 8, 8)
    losses = []
    for contrast in ((0, 0), (2, 2)):
        _step(strat, mock_env, contrast, maps=[_maps(), _maps()])
        losses.append(strat.get_last_metrics()["loss_image_cycle"])
    assert not torch.isclose(*losses, rtol=1e-3)


def test_equal_fractional_t1_and_t2_shifts_cost_the_same(mock_env):
    strat = _twin(mock_env, _cfg())
    mock_env.generator.return_value = torch.rand(2, 1, 8, 8)
    losses = []
    for channel, span in ((1, 3900.0), (2, 290.0)):
        again = _maps()
        again[:, channel] += 0.1 * span
        _step(strat, mock_env, maps=[_maps(), again])
        losses.append(strat.get_last_metrics()["loss_param_cycle"])
    torch.testing.assert_close(losses[0], losses[1])
    torch.testing.assert_close(losses[0], torch.tensor(0.5 * 0.1 / 3))


def test_gradient_reaches_the_generator_and_the_estimator(mock_env):
    strat = _twin(mock_env, _cfg())
    strat.lambda_adv, strat.lambda_cycle = 0.0, 0.0  # leave the twin terms alone
    fake = torch.rand(2, 1, 8, 8, requires_grad=True)
    mock_env.generator.return_value = fake
    _step(strat, mock_env).backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    for param in strat.estimator.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "weights",
    [
        {"image_cycle_weight": None},
        {"param_cycle_weight": None},
        {"image_cycle_weight": 0.0, "param_cycle_weight": 0.0},
    ],
)
def test_missing_or_all_zero_weights_raise(mock_env, weights):
    with pytest.raises(ValueError, match="not both 0"):
        _twin(mock_env, _cfg(**weights))


@pytest.mark.parametrize("cfg", [None, CycleBlochConfig()])
def test_a_field_independent_backward_model_raises(mock_env, cfg):
    mock_env.config.training.cycle_bloch = cfg
    with (
        patch("spectramr.infrastructure.di.di_container.resolve_service"),
        pytest.raises(ValueError, match="ulf_forward or epg_tse"),
    ):
        CycleBlochDigitalTwinStrategy(env=mock_env)


def test_a_multichannel_generator_output_raises(mock_env):
    strat = _twin(mock_env, _cfg())
    mock_env.generator.return_value = torch.rand(2, 2, 8, 8)
    with pytest.raises(ValueError, match="1-channel"):
        _step(strat, mock_env)


@pytest.mark.parametrize("name", ["image_cycle_weight", "param_cycle_weight"])
def test_the_plain_strategy_refuses_the_twin_weights(mock_env, name):
    cfg = _cfg(image_cycle_weight=None, param_cycle_weight=None).model_copy(update={name: 1.0})
    mock_env.config.data.multi_contrast.enabled = True
    mock_env.config.data.multi_contrast.contrast_map = {"T1": 0, "T2": 1, "FLAIR": 2}
    with pytest.raises(ValueError, match="read only by"):
        _build(mock_env, cfg, 0.3)


@pytest.mark.parametrize("name", ["image_cycle_weight", "param_cycle_weight"])
def test_a_negative_weight_is_rejected_by_the_schema(name):
    with pytest.raises(ValidationError, match=name):
        _cfg(**{name: -1.0})
