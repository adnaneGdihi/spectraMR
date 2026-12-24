"""Schema tests for ``training.disentangled_vae``."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.disentangled_vae import DisentangledVAEConfig

_ARMS = Path(__file__).resolve().parents[5] / "experiments" / "inprogress" / "vae_latent"


def test_default_keeps_the_fixed_pair():
    assert DisentangledVAEConfig().physics_source == "fixed_t1w_64mt_3t"


@pytest.mark.parametrize("source", ["paired_field_stamps", "single_field"])
def test_advertised_sources_load(source):
    assert DisentangledVAEConfig(physics_source=source).physics_source == source


def test_unknown_source_raises():
    with pytest.raises(ValidationError, match="physics_source"):
        DisentangledVAEConfig(physics_source="batch")


def test_unknown_key_raises():
    with pytest.raises(ValidationError, match="contrast"):
        DisentangledVAEConfig(contrast="T1w")


@pytest.mark.parametrize(
    ("arm", "source"),
    [
        ("experiment_52_disentangled_vae.yaml", "paired_field_stamps"),
        ("experiment_55_disentangled_representation.yaml", "single_field"),
    ],
)
def test_arms_declare_their_source(arm, source):
    from spectramr.config.settings import TrainingSettings

    settings = TrainingSettings.from_yaml(_ARMS / arm)
    assert settings.training.disentangled_vae.physics_source == source


@pytest.mark.parametrize("family", [None, "vae", "disentangled"])
def test_inference_family_is_optional_and_closed(family):
    assert DisentangledVAEConfig(inference_family=family).inference_family == family


def test_unknown_inference_family_raises():
    with pytest.raises(ValidationError, match="inference_family"):
        DisentangledVAEConfig(inference_family="reconstruction")


def test_anatomy_reduction_defaults_to_the_old_literal_and_refuses_non_scalar():
    assert DisentangledVAEConfig().anatomy_reduction == "mean"
    assert DisentangledVAEConfig(anatomy_reduction="sum").anatomy_reduction == "sum"
    with pytest.raises(ValidationError, match="anatomy_reduction"):
        DisentangledVAEConfig(anatomy_reduction="none")
