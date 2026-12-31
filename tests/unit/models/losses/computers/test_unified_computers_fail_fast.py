"""Regression: unified GAN/VAE/disentangled computers must fail loud, not collapse to bare L1.

Review finding (2026-07-01): the computers once swallowed a loss-build failure and fell
through to a minimal L1-only stack. They now build no stack at all: they read the
director's ``env.losses`` (non-negotiable 26), so a config without that stack raises, and
the modules they hold are the director's instances, not copies.

The ONLY sanctioned fallback is "no config supplied" (``config is None``).
"""

import pytest

torch = pytest.importorskip("torch")

from spectramr.config.settings import TrainingSettings  # noqa: E402
from spectramr.domain.exceptions import ConfigurationError  # noqa: E402
from spectramr.models.losses.computers.unified_disentangled import (  # noqa: E402
    UnifiedDisentangledLossComputer,
)
from spectramr.models.losses.computers.unified_gan import (  # noqa: E402
    UnifiedGANLossComputer,
)
from spectramr.models.losses.computers.unified_vae import (  # noqa: E402
    UnifiedVAELossComputer,
)
from tests.fixtures.run_losses import director_losses  # noqa: E402

_CPU = torch.device("cpu")


def _settings(**losses: object) -> TrainingSettings:
    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "l1", "weight": 1.0}, {"name": "ssim", "weight": 0.1}],
                "reconstruction": {"warmup_iterations": 0},
                **losses,
            },
        }
    )


@pytest.mark.parametrize(
    "computer_cls",
    [UnifiedGANLossComputer, UnifiedVAELossComputer, UnifiedDisentangledLossComputer],
)
def test_a_real_config_without_the_directors_losses_raises(computer_cls: type) -> None:
    with pytest.raises(ConfigurationError, match=r"env\.losses"):
        computer_cls(config=_settings(), device=_CPU)


def test_a_non_mapping_losses_argument_raises() -> None:
    with pytest.raises(TypeError, match="mapping"):
        UnifiedGANLossComputer(config=_settings(), device=_CPU, losses=object())  # type: ignore[arg-type]


def test_the_computers_hold_the_directors_instances() -> None:
    """One stack per run: every module a computer keeps is the director's object."""
    settings = _settings(gan={"enable_adversarial": True, "gan_loss_type": "lsgan"})
    env = director_losses(settings)
    gan = UnifiedGANLossComputer(settings, _CPU, losses=env)
    assert gan.l1_loss_fn is env["l1"] and gan.adversarial_loss_fn is env["adversarial"]
    vae = UnifiedVAELossComputer(_settings(), _CPU, losses=(vae_env := director_losses(_settings())))
    assert vae.reconstruction_loss_fn is vae_env[vae.reconstruction_name]
    dis_env = director_losses(_settings(reconstruction={"loss_type": "l1", "warmup_iterations": 0}))
    dis = UnifiedDisentangledLossComputer(
        _settings(reconstruction={"loss_type": "l1", "warmup_iterations": 0}), _CPU, losses=dis_env
    )
    assert all(dis.losses[k] is dis_env[k] for k in dis_env)


# The VAE computer has no config-less fallback: it raises (decision 16; test_unified_vae.py).
@pytest.mark.parametrize(
    "computer_cls",
    [UnifiedGANLossComputer, UnifiedDisentangledLossComputer],
)
def test_no_config_uses_minimal_fallback(computer_cls: type) -> None:
    """``config is None`` is the ONLY sanctioned minimal-fallback path — it must
    still construct cleanly (no raise) so direct scripting/tests keep working."""
    comp = computer_cls(config=None, device=torch.device("cpu"))
    assert comp is not None


def test_a_switched_on_adversarial_missing_from_the_stack_raises() -> None:
    """A partial ``fit(losses=...)`` must not train a GAN without its adversarial term."""
    settings = _settings(gan={"enable_adversarial": True, "gan_loss_type": "lsgan"})
    partial = {k: v for k, v in director_losses(settings).items() if k != "adversarial"}
    with pytest.raises(ConfigurationError, match="no 'adversarial' module"):
        UnifiedGANLossComputer(settings, _CPU, losses=partial)
