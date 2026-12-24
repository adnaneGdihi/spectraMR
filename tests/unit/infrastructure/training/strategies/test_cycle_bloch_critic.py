"""CycleBloch critic resolution: losses.gan -> adversarial loss spec."""

import pytest

from spectramr.config.schemas.loss import GANLossesConfig, LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.cycle_bloch_critic import resolve_critic
from spectramr.models.losses.weights import build_loss_weight_table

_WGAN = {"gan_loss_type": "wgan-gp", "enable_gradient_penalty": True}


def _resolve(gan, entries=()):
    losses = LossConfigSchema(gan=gan, image_losses=list(entries), policy={"output_domain": "image"})
    return resolve_critic(gan, build_loss_weight_table(losses))


def test_resolve_critic_absent_block_is_lsgan():
    spec = _resolve(None)
    assert (spec.name, spec.loss_name, spec.d_scale, spec.uses_gp) == (
        "lsgan",
        "gan_lsgan",
        0.5,
        False,
    )


def test_resolve_critic_reads_the_gradient_penalty_for_wgan_gp():
    spec = _resolve(GANLossesConfig(**_WGAN, lambda_gp=5.0))
    assert (spec.loss_name, spec.uses_gp, spec.lambda_gp) == ("gan_wgan", True, 5.0)
    with pytest.raises(ValueError, match="not implemented"):
        _resolve(GANLossesConfig(gan_loss_type="hinge"))


def test_the_gradient_penalty_weight_is_the_lambda():
    assert _resolve(GANLossesConfig(**_WGAN, lambda_gp=7.0)).lambda_gp == 7.0
    assert _resolve(GANLossesConfig(**_WGAN)).lambda_gp == 1.0


def test_a_lambda_and_a_list_entry_at_different_weights_raise():
    with pytest.raises(ConfigurationError):
        _resolve(GANLossesConfig(**_WGAN, lambda_gp=5.0), [{"name": "gradient_penalty", "weight": 7.0}])


def test_a_disabled_gradient_penalty_entry_raises_for_wgan_gp():
    entry = {"name": "gradient_penalty", "weight": 10.0, "enabled": False}
    with pytest.raises(ValueError, match="disables it"):
        _resolve(GANLossesConfig(**_WGAN, lambda_gp=10.0), [entry])
