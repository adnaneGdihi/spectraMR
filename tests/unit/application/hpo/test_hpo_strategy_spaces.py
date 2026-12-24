"""Per-strategy default HPO search spaces: families, gates and the knob table against the schema."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from spectramr.application.hpo.strategy_spaces import (
    KNOBS,
    Knob,
    default_space,
    family_applies,
    resolve_strategy_class,
)
from spectramr.application.hpo.validation import classify_path
from spectramr.config.settings import TrainingSettings

TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"


def _settings(**mut):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    for dotted, value in mut.items():
        node = cfg
        *head, leaf = dotted.split("__")
        for k in head:
            node = node[k]
        node[leaf] = value
    return TrainingSettings.settings_from_dict(copy.deepcopy(cfg))


def test_every_knob_path_is_in_the_schema() -> None:
    """PLANTED by schema drift: a renamed field must turn this red, not become a silent no-op."""
    assert [k.path for k in KNOBS if classify_path(k.path) == "missing"] == []


def test_families_follow_the_class_hierarchy() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.vae import VAETrainingStrategy

    assert family_applies("adversarial", GANTrainingStrategy)
    assert family_applies("diffusion", DiffusionTrainingStrategy)
    assert family_applies("vae", VAETrainingStrategy)
    assert not family_applies("vqvae", VAETrainingStrategy)
    assert family_applies("core", ReconstructionTrainingStrategy)
    assert not family_applies("adversarial", ReconstructionTrainingStrategy)
    assert not family_applies("diffusion", ReconstructionTrainingStrategy)
    with pytest.raises(KeyError):
        family_applies("nonsense", ReconstructionTrainingStrategy)


def test_reconstruction_gets_only_the_shared_core() -> None:
    space = default_space(_settings())
    assert set(space) == {
        "optimization.optimizer.learning_rate",
        "optimization.optimizer.weight_decay",
        "optimization.optimizer.beta1",
        "optimization.optimizer.beta2",
    }


def test_a_gated_off_knob_is_omitted_and_switching_it_on_adds_it() -> None:
    assert "ema.decay" not in default_space(_settings())
    assert "ema.decay" in default_space(_settings(ema__enabled=True))


def test_diffusion_and_adversarial_families_add_their_knobs() -> None:
    diff = _settings(training__training_mode="diffusion")
    assert resolve_strategy_class(diff).__name__ == "DiffusionTrainingStrategy"
    assert "training.diffusion.timesteps" in default_space(diff)
    gan = _settings(training__training_mode="gan", losses__gan=_gan_block())
    assert "losses.gan.lambda_adv" in default_space(gan)


def _gan_block() -> dict:
    block = yaml.safe_load(TEMPLATE.read_text())["losses"]["gan"]
    block["enable_adversarial"] = True
    return block


def test_every_default_knob_range_is_valid_on_a_matching_arm() -> None:
    from spectramr.application.hpo.validation import validate_search_space

    cfg = yaml.safe_load(TEMPLATE.read_text())
    cfg["training"]["training_mode"] = "diffusion"
    cfg["ema"]["enabled"] = True
    settings = TrainingSettings.settings_from_dict(copy.deepcopy(cfg))
    cls = resolve_strategy_class(settings)
    space = default_space(settings, cls)
    assert len(space) >= 9
    validate_search_space(space, cfg, settings, cls)


def test_knob_rows_are_frozen() -> None:
    with pytest.raises(AttributeError):
        Knob("a", ("uniform", 0, 1), "core", lambda s: None).path = "b"  # type: ignore[misc]
