"""Every ``fit()`` paradigm default survives the loss builder call ``fit()`` makes.

``_PARADIGM_DEFAULTS`` injects a ``losses:`` block programmatically, so no file
under ``experiments/`` carries these shapes and a corpus census over YAML cannot
see them. That blind spot is not hypothetical: a guard added to ``LossBuilder``
in 2026-09 refused ``losses.latent.lambda_kl``, which only the ``vae`` and
``vqvae`` defaults declare, and the 656-arm YAML census stayed green.

The call under test is the one ``pipelines/fit.py`` makes, not a convenient
subset of it — the builder's eight ``build_*`` methods are aliases for the same
dynamic pass, so a chain that omits one proves nothing the single call does not.
"""

from __future__ import annotations

import pytest
import torch


def _paradigms() -> list[str]:
    from spectramr.pipelines.fit import _PARADIGM_ALIASES, _PARADIGM_DEFAULTS

    return sorted(set(_PARADIGM_DEFAULTS) | set(_PARADIGM_ALIASES))


def _settings_for(paradigm: str, losses: dict | None = None):
    """The config ``fit()`` assembles for one paradigm, minus the runtime knobs."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.pipelines.fit import _PARADIGM_ALIASES, _PARADIGM_DEFAULTS

    family = _PARADIGM_ALIASES.get(paradigm, paradigm)
    defaults = _PARADIGM_DEFAULTS[family]
    training = dict(defaults["training"])
    training.setdefault("strategy_class", paradigm)
    training["epochs"] = 1
    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "checkpoint": {},
            "losses": defaults["losses"] if losses is None else losses,
            "training": training,
        }
    )


def test_the_sweep_covers_every_declared_paradigm():
    """A shrunken target list would make the parametrised test below vacuous."""
    from spectramr.pipelines.fit import _PARADIGM_ALIASES, _PARADIGM_DEFAULTS

    paradigms = _paradigms()
    assert len(paradigms) >= 17, paradigms
    assert {"reconstruction", "gan", "vae", "vqvae", "diffusion"} <= set(paradigms)
    # Every alias must route to a real block, or its row is untested rather than passing.
    unrouted = sorted(t for t in _PARADIGM_ALIASES.values() if t not in _PARADIGM_DEFAULTS)
    assert not unrouted, unrouted


@pytest.mark.parametrize("paradigm", _paradigms())
def test_paradigm_default_losses_build(paradigm):
    """``pipelines/fit.py``'s own call, verbatim.

    A paradigm whose defaults cannot build is a run that cannot start, and the
    defaults are what an author gets when they name a paradigm and write no
    ``losses:`` block at all.
    """
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder

    settings = _settings_for(paradigm)
    LossBuilder(settings, torch.device("cpu")).build_reconstruction_losses().build()


def test_the_vae_defaults_declare_a_lambda_only_kl():
    """Pins the shape that made the guard's false refusal reachable.

    If ``vae`` ever migrates ``lambda_kl`` onto a domain list, the case above
    stops covering the lambda-only path and this test says so.
    """
    from spectramr.pipelines.fit import _PARADIGM_DEFAULTS

    losses = _PARADIGM_DEFAULTS["vae"]["losses"]
    assert losses["latent"]["lambda_kl"] == 1.0
    assert not any(e.get("name") == "kl" for e in losses.get("image_losses", []))


@pytest.mark.parametrize("paradigm", _paradigms())
def test_paradigm_default_l1_is_not_warmup_gated(paradigm):
    """A default whose only step-0 term is ``l1`` must not gate it: the step-0 zero-loss guard raises."""
    from spectramr.models.losses.weights import build_loss_weight_table, resolve_loss_weight
    from spectramr.pipelines.fit import _PARADIGM_ALIASES, _PARADIGM_DEFAULTS

    losses = _PARADIGM_DEFAULTS[_PARADIGM_ALIASES.get(paradigm, paradigm)]["losses"]
    if not any(t["name"] == "l1" for t in losses.get("image_losses", [])):
        pytest.skip("default declares no l1")
    table = build_loss_weight_table(_settings_for(paradigm).losses)
    assert resolve_loss_weight(table, "l1", iteration=0) == 1.0


def _assert_gan_gates_held_at_step_0(settings) -> None:
    """Through the computer's own weight path: l1 trains at step 0, adversarial waits."""
    from spectramr.models.losses.computers import UnifiedGANLossComputer
    from tests.fixtures.run_losses import director_losses

    computer = UnifiedGANLossComputer(config=settings, losses=director_losses(settings))
    warmup = settings.losses.reconstruction.warmup_iterations
    assert computer._get_loss_weight("l1", iteration=0) == 1.0
    assert computer._get_loss_weight("adversarial", iteration=0) == 0.0
    assert computer._get_loss_weight("adversarial", iteration=warmup) == 1.0
    if "perceptual" in computer._weight_table:
        assert computer._get_loss_weight("perceptual", iteration=0) == 0.0


def test_gan_default_holds_adversarial_through_the_warmup():
    """Only ``l1`` leaves the gate: a GAN must not train adversarially from step 0."""
    settings = _settings_for("gan")
    assert settings.losses.reconstruction.warmup_iterations > 0
    _assert_gan_gates_held_at_step_0(settings)


def test_a_zero_warmup_window_fails_the_gan_assertion():
    """Planted: ``warmup_iterations: 0`` ungates every term, which the check above must catch."""
    from spectramr.pipelines.fit import _PARADIGM_DEFAULTS

    planted = {**_PARADIGM_DEFAULTS["gan"]["losses"], "reconstruction": {"warmup_iterations": 0}}
    with pytest.raises(AssertionError, match="adversarial"):
        _assert_gan_gates_held_at_step_0(_settings_for("gan", losses=planted))
