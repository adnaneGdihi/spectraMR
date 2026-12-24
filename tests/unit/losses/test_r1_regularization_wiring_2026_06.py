"""Regression: R1 regularization must actually fire, and apply lambda_r1 once.

Two bugs in ``UnifiedGANLossComputer``:

* ``_should_apply_r1`` did ``hasattr(self.config, "r1_interval")`` on the full
  ``TrainingSettings`` — but the R1 knobs live at ``losses.gan.r1_interval`` /
  ``losses.gan.enable_r1``, so the gate was always False and R1 never fired
  (CLAUDE.md pitfall #15: advertised-but-unread knob).
* Behind that gate, ``lambda_r1`` was applied more than once: by the R1 module,
  by the discriminator path and by ``_stack_components``. The weight table is now
  its one owner; the module is built at weight 1.0 and returns the bare penalty.

The computer builds the module itself for an active request, and applies it on the
discriminator step only.
"""

from __future__ import annotations

import re
import types
from pathlib import Path

import pytest
import torch

from spectramr.models.losses.computers.unified_gan import UnifiedGANLossComputer
from tests.fixtures.run_losses import director_losses
from tests.utils.corpus import tracked_yamls


class _GanLosses:
    """Fake ``config.losses`` exposing both the ``.gan`` attribute (used by the
    R1 gate) and ``model_dump()`` (used by ``_get_loss_weight``)."""

    def __init__(self, **gan):
        self._gan = gan

    @property
    def gan(self):
        return types.SimpleNamespace(**self._gan)

    def model_dump(self):
        return {"gan": dict(self._gan)}


def _config(**gan):
    return types.SimpleNamespace(losses=_GanLosses(**gan))


def test_r1_gate_reads_nested_gan_config():
    c = object.__new__(UnifiedGANLossComputer)
    c.config = _config(r1_interval=16, enable_r1=True, lambda_r1=10.0)
    assert c._should_apply_r1(epoch=0, iteration=16) is True
    assert c._should_apply_r1(epoch=0, iteration=15) is False


def test_r1_disabled_when_enable_flag_false():
    c = object.__new__(UnifiedGANLossComputer)
    c.config = _config(r1_interval=16, enable_r1=False, lambda_r1=10.0)
    assert c._should_apply_r1(epoch=0, iteration=16) is False


def _settings(**losses):
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "l2", "weight": 0.5}],
                "gan": {"enable_r1": True, "lambda_r1": 10.0, "r1_interval": 1},
                **losses,
            },
        }
    )


def _computer(settings):
    """The computer as production builds it, R1 module included; no adversarial term."""
    c = UnifiedGANLossComputer(config=settings, losses=director_losses(settings))
    c.adversarial_loss_fn = None
    return c


def _critic() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Conv2d(1, 1, 3, padding=1)


def _bare_penalty(critic: torch.nn.Module, real: torch.Tensor) -> torch.Tensor:
    x = real.detach().requires_grad_(True)
    (grad,) = torch.autograd.grad(critic(x).sum(), x)
    return 0.5 * grad.flatten(1).pow(2).sum(1).mean()


def test_the_builder_hands_the_r1_module_no_weight_of_its_own():
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder

    kwargs = LossBuilder(_settings(), torch.device("cpu"))._schema_loss_kwargs()
    assert kwargs["r1_regularization"] == {"weight": 1.0}


def test_lambda_r1_lands_once_on_the_discriminator_step():
    c, critic, real = _computer(_settings()), _critic(), torch.rand(2, 1, 4, 4)

    out = c.compute_discriminator_loss(
        real=real, fake=torch.rand(2, 1, 4, 4), discriminator=critic, epoch=0, iteration=1
    )

    assert torch.allclose(out.total, 10.0 * _bare_penalty(critic, real)), out.total


def test_the_computer_builds_r1_only_for_an_active_request():
    from spectramr.models.losses.gan_loss_library import R1RegularizationLoss

    on = _settings()
    requested = UnifiedGANLossComputer(config=on, losses=director_losses(on)).r1_regularizer
    assert isinstance(requested, R1RegularizationLoss) and requested.weight == 1.0
    off = _settings(gan={"enable_r1": False, "lambda_r1": 10.0, "r1_interval": 1})
    assert UnifiedGANLossComputer(config=off, losses=director_losses(off)).r1_regularizer is None


def test_r1_never_enters_the_generator_total():
    """R1 penalises the critic at real samples; the generator's objective has no such term."""
    c, critic = _computer(_settings()), _critic()
    pred, target = torch.rand(2, 1, 4, 4, requires_grad=True), torch.rand(2, 1, 4, 4)
    kwargs = {"pred": pred, "target": target, "discriminator": critic, "iteration": 1}

    with_r1 = c.compute(**kwargs)
    c.r1_regularizer = None
    without = c.compute(**kwargs)

    assert "r1_penalty" not in with_r1.components
    assert torch.equal(with_r1.total, without.total)


def test_an_off_interval_step_never_calls_the_critic_for_r1():
    settings = _settings(gan={"enable_r1": True, "lambda_r1": 10.0, "r1_interval": 16})
    c, critic, real = _computer(settings), _critic(), torch.rand(2, 1, 4, 4)
    calls: list[int] = []
    c.r1_regularizer.register_forward_hook(lambda *_: calls.append(1))
    step = {"real": real, "fake": torch.rand(2, 1, 4, 4), "discriminator": critic, "epoch": 0}

    off = c.compute_discriminator_loss(**step, iteration=15)
    assert not calls and "r1_penalty" not in off.components
    on = c.compute_discriminator_loss(**step, iteration=16)
    assert calls == [1]
    assert torch.allclose(on.total, 10.0 * _bare_penalty(critic, real))


def test_the_penalty_trains_the_critic_and_nothing_upstream():
    c, critic = _computer(_settings()), _critic()
    real = torch.rand(2, 1, 4, 4, requires_grad=True)

    out = c.compute_discriminator_loss(
        real=real, fake=torch.rand(2, 1, 4, 4), discriminator=critic, epoch=0, iteration=1
    )
    out.total.backward()

    assert real.grad is None
    assert critic.weight.grad is not None and critic.weight.grad.abs().sum() > 0


def test_the_warmup_gate_reaches_r1():
    """The table owns the weight, so a warm-up declared on ``r1`` masks the term."""
    settings = _settings(reconstruction={"warmup_iterations": 5, "warmup_losses": ["r1"]})
    c, critic, real = _computer(settings), _critic(), torch.rand(2, 1, 4, 4)
    step = {"real": real, "fake": torch.rand(2, 1, 4, 4), "discriminator": critic, "epoch": 0}

    during = c.compute_discriminator_loss(**step, iteration=1).total
    after = c.compute_discriminator_loss(**step, iteration=5).total

    assert torch.allclose(during, torch.zeros(()))
    assert torch.allclose(after, 10.0 * _bare_penalty(critic, real))


def test_a_strategy_that_does_not_declare_r1_refuses_the_request():
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    stub = type("GanStub", (), {"applies_r1": GANTrainingStrategy.applies_r1})()
    stub.config = _settings()
    with pytest.raises(ConfigurationError, match="GanStub never applies R1"):
        GANTrainingStrategy._refuse_unapplied_r1(stub)


_R1_REQUEST = re.compile(
    r"^\s*enable_r1:\s*true\b|^\s*-?\s*name:\s*['\"]?(r1|r1_regularization)['\"]?\s*(#.*)?$",
    re.M,
)


def test_only_the_arm_whose_strategy_applies_r1_requests_it():
    """Corpus guard: an R1 request in an experiment YAML is honoured by the arm's strategy."""
    root = Path(__file__).resolve().parents[3]
    requesting = {
        str(p.relative_to(root))
        for p in tracked_yamls(root / "experiments")
        # Run trees under experiments/results copy arms from other checkouts; not the corpus.
        if p.relative_to(root).parts[:2] != ("experiments", "results")
        and _R1_REQUEST.search(p.read_text(encoding="utf-8"))
    }
    assert requesting == {
        "experiments/inprogress/mrixfields2026/baselines/baseline_stargan_v2_task3.yaml",
        "experiments/inprogress/kspace_filling/experiment_11_sense_bridge_critic.yaml",
        "experiments/inprogress/kspace_filling_fastmri_brain/"
        "fastmri_brain_experiment_11_sense_bridge_critic.yaml",
        "experiments/inprogress/kspace_filling_fastmri_knee/"
        "fastmri_knee_experiment_11_sense_bridge_critic.yaml",
    }


@pytest.mark.parametrize(
    "text",
    ["    enable_r1: true\n", "  - name: r1_regularization   # penalty\n", "  - name: 'r1'\n"],
)
def test_the_corpus_guard_sees_each_request_shape(text):
    assert _R1_REQUEST.search(text)
    assert not _R1_REQUEST.search("    enable_r1: false\n    lambda_r1: 1.0\n")


# ---------------------------------------------------------------------------
# Critic-loss scaling and lazy R1: each knob both ways, defaults unchanged
# ---------------------------------------------------------------------------

_HINGE = {"enable_adversarial": True, "lambda_adv": 0.01, "gan_loss_type": "hinge"}


def _d_step(gan: dict, *, iteration: int):
    """One discriminator loss through the production-built computer, on a seeded stub."""
    settings = _settings(gan={**_HINGE, **gan})
    c, critic = UnifiedGANLossComputer(config=settings, losses=director_losses(settings)), _critic()
    torch.manual_seed(1)
    real, fake = torch.rand(2, 1, 4, 4), torch.rand(2, 1, 4, 4)
    out = c.compute_discriminator_loss(
        real=real, fake=fake, discriminator=critic, epoch=0, iteration=iteration
    )
    return out, critic, real, fake


def _hinge(critic: torch.nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    return torch.relu(1 - critic(real)).mean() + torch.relu(1 + critic(fake)).mean()


def test_the_critic_loss_is_scaled_by_lambda_adv_unless_declared_otherwise():
    scaled, critic, real, fake = _d_step({}, iteration=1)
    unscaled, *_ = _d_step({"scale_critic_loss_by_lambda_adv": False}, iteration=1)

    assert torch.allclose(scaled.total, 0.01 * _hinge(critic, real, fake))
    assert torch.allclose(unscaled.total, _hinge(critic, real, fake))


def test_lazy_scaling_multiplies_the_r1_weight_by_the_interval_on_firing_steps():
    r1 = {"enable_r1": True, "lambda_r1": 2.0, "r1_interval": 4}
    plain, critic, real, fake = _d_step(r1, iteration=4)
    lazy, *_ = _d_step({**r1, "r1_lazy_scaling": True}, iteration=4)
    off_step, *_ = _d_step({**r1, "r1_lazy_scaling": True}, iteration=3)

    adversarial, penalty = 0.01 * _hinge(critic, real, fake), _bare_penalty(critic, real)
    assert torch.allclose(plain.total, adversarial + 2.0 * penalty)
    assert torch.allclose(lazy.total, adversarial + 4 * 2.0 * penalty)
    # The reported component stays the unweighted penalty either way.
    assert torch.equal(lazy.components["r1_penalty"], plain.components["r1_penalty"])
    assert torch.allclose(off_step.total, adversarial)


def test_the_new_knobs_at_their_defaults_change_no_number():
    r1 = {"enable_r1": True, "lambda_r1": 2.0, "r1_interval": 4}
    explicit = {**r1, "r1_lazy_scaling": False, "scale_critic_loss_by_lambda_adv": True}
    for iteration in (3, 4):
        implicit_out, *_ = _d_step(r1, iteration=iteration)
        explicit_out, *_ = _d_step(explicit, iteration=iteration)
        assert implicit_out.components.keys() == explicit_out.components.keys()
        assert torch.equal(implicit_out.total, explicit_out.total)
        for key, value in implicit_out.components.items():
            assert torch.equal(value, explicit_out.components[key]), key


@pytest.mark.parametrize(
    "gan",
    [
        {"r1_lazy_scaling": True},
        {"r1_lazy_scaling": True, "enable_r1": True, "r1_interval": 1},
        {"r1_lazy_scaling": "sometimes", "enable_r1": True},
        {"scale_critic_loss_by_lambda_adv": "no"},
    ],
)
def test_the_schema_refuses_a_contradictory_or_unknown_declaration(gan):
    from pydantic import ValidationError

    from spectramr.config.schemas.loss import GANLossesConfig

    with pytest.raises(ValidationError):
        GANLossesConfig.model_validate(gan)


def test_the_sense_bridge_arms_start_with_lazy_r1_at_gamma_four():
    """The three arms: lazy R1 at 16 x 4 on firing steps, unscaled critic loss, startable."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.optimizer_resolution import resolve_optimizer_spec
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    root = Path(__file__).resolve().parents[3]
    arms = [
        p
        for p in tracked_yamls(root / "experiments/inprogress", "*experiment_11_sense_bridge_critic.yaml")
        if p.parent.parent == root / "experiments/inprogress"
    ]
    assert len(arms) == 3
    for arm in arms:
        cfg = TrainingSettings.from_yaml(str(arm))
        gan = cfg.losses.gan
        assert (gan.enable_r1, gan.lambda_r1, gan.r1_interval) == (True, 4.0, 16)
        assert gan.r1_lazy_scaling is True and gan.scale_critic_loss_by_lambda_adv is False
        assert cfg.parallel.deepspeed.zero_stage == 0

        computer = UnifiedGANLossComputer(config=cfg, losses=director_losses(cfg))
        assert computer.adversarial_loss_fn.critic_loss_weight == 1.0
        assert computer._get_loss_weight("r1_penalty", iteration=16) * gan.r1_interval == 64.0
        critic = resolve_optimizer_spec(cfg.optimization, role="discriminator").params["betas"]
        assert critic == (0.0, 0.99)

        strategy = object.__new__(DiffusionTrainingStrategy)
        strategy.config = cfg
        strategy.env = types.SimpleNamespace(config=cfg, discriminator=torch.nn.Identity())
        strategy._refuse_unapplied_r1()
        strategy._refuse_unread_critic_knobs()
