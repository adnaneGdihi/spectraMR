"""The model fact reads the factory's build route, and a disagreement with the registry shows."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.plan_facts.model import model_fact
from spectramr.models.factories.model_factory import get_model_factory
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

ARMS = Path(__file__).resolve().parents[5] / "experiments/inprogress"

REAL = {
    "self_supervised/ssdu_m4raw_r4.yaml": "direct",
    "diffusion/baseline_m4raw_ddpm_rss.yaml": "direct",
    "n2n/n2n_a_r2r_single_ex_m4raw.yaml": "direct",
    "gans/beta_vae_gan.yaml": "direct",
    "promoted/exp_promoted_stochastic_interpolants.yaml": "direct",
}


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _with_model_type(settings: TrainingSettings, model_type: str) -> TrainingSettings:
    return settings.model_copy(
        update={"model": settings.model.model_copy(update={"model_type": model_type})}
    )


@pytest.fixture(scope="module", params=sorted(REAL))
def arm(request) -> tuple[str, TrainingSettings]:
    return request.param, TrainingSettings.from_yaml(ARMS / request.param)


def test_the_sample_declares_model_kwargs() -> None:
    """Keeps the fates comparison below from passing on empty tuples alone."""
    declared = [n for n in REAL if TrainingSettings.from_yaml(ARMS / n).model.model_kwargs]
    assert len(declared) >= 2


def test_a_real_arm_reads_the_factory_route_and_its_rank(arm) -> None:
    name, settings = arm
    fact = model_fact(settings)
    route, factory_cls = get_model_factory().model_creator.generator_kwargs_route(
        settings.model.model_type
    )
    assert fact.route == REAL[name] == route
    assert factory_cls is not None and fact.factory_class == _dotted(factory_cls)
    assert fact.classes_agree and fact.errors == ()
    assert fact.spatial_rank == resolve_model_spatial_dims(settings.model)


def test_a_registry_class_other_than_the_factory_class_is_recorded(
    ssdu_settings, monkeypatch
) -> None:
    import spectramr.models.registry as registry

    other = type("RegistryOnly", (), {})
    monkeypatch.setattr(registry, "get_model_class", lambda name: other)
    fact = model_fact(ssdu_settings)
    assert not fact.classes_agree
    assert fact.registry_class == _dotted(other) and fact.factory_class is not None


def test_pggs_pipeline_builds_a_class_the_registry_does_not_name(ssdu_settings) -> None:
    fact = model_fact(_with_model_type(ssdu_settings, "pggs_pipeline"))
    assert fact.route == "direct" and not fact.classes_agree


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
