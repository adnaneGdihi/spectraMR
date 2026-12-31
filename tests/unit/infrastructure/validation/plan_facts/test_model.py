"""The model fact reads the class training builds, and a disagreement with the registry shows."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.plan_facts.model import model_fact
from spectramr.models.construction.lookup import generator_class
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

ARMS = Path(__file__).resolve().parents[5] / "experiments/inprogress"

REAL = (
    "self_supervised/ssdu_m4raw_r4.yaml",
    "diffusion/baseline_m4raw_ddpm_rss.yaml",
    "n2n/n2n_a_r2r_single_ex_m4raw.yaml",
    "gans/beta_vae_gan.yaml",
    "promoted/exp_promoted_stochastic_interpolants.yaml",
)


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _with_model_type(settings: TrainingSettings, model_type: str) -> TrainingSettings:
    return settings.model_copy(
        update={"model": settings.model.model_copy(update={"model_type": model_type})}
    )


@pytest.fixture(scope="module", params=REAL)
def arm(request) -> TrainingSettings:
    return TrainingSettings.from_yaml(ARMS / request.param)


def test_the_sample_declares_model_kwargs() -> None:
    """Keeps the fates comparison below from passing on empty tuples alone."""
    declared = [n for n in REAL if TrainingSettings.from_yaml(ARMS / n).model.model_kwargs]
    assert len(declared) >= 2


def test_a_real_arm_reads_the_built_class_and_its_rank(arm) -> None:
    fact = model_fact(arm)
    built = generator_class(arm.model.model_type)
    assert built is not None and fact.factory_class == _dotted(built)
    assert fact.classes_agree and fact.errors == ()
    assert fact.spatial_rank == resolve_model_spatial_dims(arm.model)


def test_a_registry_class_other_than_the_built_class_is_recorded(
    ssdu_settings, monkeypatch
) -> None:
    import spectramr.models.registry as registry

    other = type("RegistryOnly", (), {})
    monkeypatch.setattr(registry, "get_model_class", lambda name: other)
    fact = model_fact(ssdu_settings)
    assert not fact.classes_agree
    assert fact.registry_class == _dotted(other) and fact.factory_class is not None


def test_pggs_pipeline_builds_the_class_the_registry_names(ssdu_settings) -> None:
    fact = model_fact(_with_model_type(ssdu_settings, "pggs_pipeline"))
    assert fact.classes_agree and fact.factory_class.endswith(".PGGSReconstructionPipeline")


def test_a_discriminator_named_as_the_generator_has_no_built_class(ssdu_settings) -> None:
    fact = model_fact(_with_model_type(ssdu_settings, "patchgan"))
    assert fact.registry_class is not None and fact.factory_class is None


def test_an_unregistered_model_is_recorded_not_raised(ssdu_settings) -> None:
    fact = model_fact(_with_model_type(ssdu_settings, "no_such_model_anywhere"))
    errors = dict(fact.errors)
    assert fact.factory_class is None and fact.registry_class is None
    assert "registry_class" in errors


def test_a_rank_the_registry_refuses_is_recorded(ssdu_settings, monkeypatch) -> None:
    import spectramr.models.registry_capability_queries as registry

    def refuse(_block):
        raise ValueError("model.spatial_dims=3 contradicts")

    monkeypatch.setattr(registry, "resolve_model_spatial_dims", refuse)
    fact = model_fact(ssdu_settings)
    assert fact.spatial_rank is None
    assert dict(fact.errors)["spatial_rank"].startswith("ValueError: ")
