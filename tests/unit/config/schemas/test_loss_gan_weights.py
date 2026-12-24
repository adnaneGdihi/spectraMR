"""Tests for translation/StarGAN loss weights on GANLossesConfig."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.loss import GANLossesConfig


class TestGANLossTranslationWeights:
    """Verify that cycle/identity/nce/style/diversity weights exist and are validated."""

    def test_gan_loss_weights_defaults(self):
        c = GANLossesConfig()
        assert c.lambda_cycle == 1.0
        assert c.lambda_identity == 1.0
        assert c.lambda_style == 1.0
        assert c.lambda_diversity == 1.0

    def test_regulariser_strengths_default_to_one(self):
        from spectramr.config.schemas.base import R1RegularizationConfig
        from spectramr.config.schemas.loss import PINNLossesConfig

        c = GANLossesConfig()
        assert (c.lambda_gp, c.lambda_r1) == (1.0, 1.0)
        assert PINNLossesConfig().lambda_unit_norm_coil == 1.0
        assert R1RegularizationConfig().weight == 1.0

    def test_gan_loss_weight_custom_values(self):
        c = GANLossesConfig(
            lambda_cycle=5.0,
            lambda_identity=0.1,
            lambda_style=0.5,
            lambda_diversity=3.0,
        )
        assert c.lambda_cycle == 5.0
        assert c.lambda_identity == 0.1
        assert c.lambda_style == 0.5
        assert c.lambda_diversity == 3.0

    def test_gan_loss_weight_negative_rejected(self):
        with pytest.raises(ValidationError):
            GANLossesConfig(lambda_cycle=-1.0)

    def test_gan_loss_weight_negative_identity_rejected(self):
        with pytest.raises(ValidationError):
            GANLossesConfig(lambda_identity=-0.1)

    def test_gan_loss_weight_negative_style_rejected(self):
        with pytest.raises(ValidationError):
            GANLossesConfig(lambda_style=-1.0)

    def test_gan_loss_weight_negative_diversity_rejected(self):
        with pytest.raises(ValidationError):
            GANLossesConfig(lambda_diversity=-1.0)

    def test_gan_loss_weight_zero_accepted(self):
        """Zero is valid (disables the loss term)."""
        c = GANLossesConfig(
            lambda_cycle=0.0,
            lambda_identity=0.0,
            lambda_style=0.0,
            lambda_diversity=0.0,
        )
        assert c.lambda_cycle == 0.0
        assert c.lambda_diversity == 0.0


class TestDomainGRLBlock:
    """``losses.gan.domain_grl`` is a strict nested block (the parent ignores unknown keys)."""

    def test_default_is_disabled(self):
        assert GANLossesConfig().domain_grl.enabled is False

    def test_enabled_loads(self):
        assert GANLossesConfig(domain_grl={"enabled": True}).domain_grl.enabled is True

    def test_unknown_key_raises(self):
        with pytest.raises(ValidationError):
            GANLossesConfig(domain_grl={"enabled": True, "alpha": 0.5})


def test_the_retired_lambda_nce_field_is_refused_by_name():
    with pytest.raises(ValueError, match="cut_patch_nce"):
        GANLossesConfig(lambda_nce=1.0)
