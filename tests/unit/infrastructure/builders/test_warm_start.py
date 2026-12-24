"""The one reader of ``model.warm_start`` and the injection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.model import ModelConfigSchema
from spectramr.config.schemas.warm_start import WarmStartConfigSchema
from spectramr.infrastructure.builders.generator_contract import resolve_contract
from spectramr.infrastructure.builders.generator_kwargs import (
    resolve_full_generator_kwargs,
    resolve_generator_kwargs,
)
from spectramr.infrastructure.builders.warm_start import (
    WarmStart,
    inject_warm_start,
    resolve_warm_start,
)

VAE = "stage1/checkpoints/best.safetensors"


def _model(model_kwargs: dict | None = None, warm_start: dict | None = None) -> SimpleNamespace:
    block = None if warm_start is None else WarmStartConfigSchema(**warm_start)
    return SimpleNamespace(model_kwargs=dict(model_kwargs or {}), warm_start=block)


def test_the_block_is_read() -> None:
    warm = resolve_warm_start(_model(warm_start={"vae_checkpoint_path": VAE, "freeze_vae": False}))
    assert warm == WarmStart(
        VAE, False, None, frozenset({"vae_checkpoint_path", "freeze_vae"}), "model.warm_start"
    )


def test_the_legacy_placement_is_not_read() -> None:
    assert resolve_warm_start(_model({"backbone_checkpoint": "s1.pt", "depth": 2})) == WarmStart()
    assert resolve_warm_start(SimpleNamespace(model_kwargs=None)) == WarmStart()


def test_error_paths_name_the_block() -> None:
    assert WarmStart().path_of("vae_checkpoint_path") == "model.warm_start.vae_checkpoint_path"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            _model({"depth": 2}, {"vae_checkpoint_path": VAE}),
            {"vae_checkpoint_path": VAE, "depth": 2},
        ),
        # An undeclared field keeps the constructor's default: nothing is injected.
        (_model({"depth": 2}, {}), {"depth": 2}),
    ],
)
def test_a_constructor_naming_a_field_receives_the_declared_value(model, expected) -> None:
    kwargs, owners = dict(model.model_kwargs), {}
    inject_warm_start(
        kwargs, model, frozenset({"vae_checkpoint_path", "freeze_vae", "depth"}), owners
    )
    assert kwargs == expected
    assert set(owners) == {"vae_checkpoint_path"} & set(expected)


def test_a_constructor_not_naming_a_field_never_receives_it() -> None:
    model = _model({"depth": 2}, {"backbone_checkpoint": "s1.pt", "freeze_vae": True})
    kwargs, owners = dict(model.model_kwargs), {}
    inject_warm_start(kwargs, model, frozenset({"depth"}), owners)
    assert kwargs == {"depth": 2} and owners == {}


def _settings(model_type: str, **model: object) -> SimpleNamespace:
    return SimpleNamespace(model=ModelConfigSchema(model_type=model_type, **model))


def test_the_block_never_reaches_a_var_kwargs_constructor_through_the_sweep() -> None:
    from spectramr.models.generators.latent_diffusion_generator import LatentDiffusionGenerator

    settings = _settings("latent_diffusion", warm_start={"backbone_checkpoint": "s1.pt"})
    kwargs = resolve_full_generator_kwargs(settings, model_cls=LatentDiffusionGenerator).kwargs
    assert "warm_start" not in kwargs and "backbone_checkpoint" not in kwargs


def test_the_resolver_pops_the_legacy_keys_and_names_their_home() -> None:
    from spectramr.models.generators.latent_diffusion_generator import LatentDiffusionGenerator

    owners: dict[str, str] = {}
    settings = _settings("latent_diffusion", model_kwargs={"freeze_vae": False})
    kwargs = resolve_generator_kwargs(
        settings, model_cls=LatentDiffusionGenerator, ssot_owners=owners
    )
    assert "freeze_vae" not in kwargs and owners["freeze_vae"] == "model.warm_start.freeze_vae"


@pytest.mark.parametrize(
    "module, name",
    [
        ("latent_diffusion_generator", "LatentDiffusionGenerator"),
        ("latent_gaussian_diffusion", "LatentGaussianDiffusion"),
        ("latent_regression_generator", "LatentRegressionGenerator"),
        ("latent_diffusion_multi_axis_cfg", "LatentDiffusionMultiAxisCFG"),
        ("latent_flow_generator", "LatentFlowGenerator"),
    ],
)
def test_every_stage1_vae_constructor_names_both_fields(module: str, name: str) -> None:
    import importlib

    cls = getattr(importlib.import_module(f"spectramr.models.generators.{module}"), name)
    assert {"vae_checkpoint_path", "freeze_vae"} <= resolve_contract(model_cls=cls).accepted


def test_the_mean_checkpoint_is_resolved_stamped_and_never_injected() -> None:
    model = _model({"depth": 2}, {"mean_checkpoint": "b/best.safetensors"})
    warm = resolve_warm_start(model)
    assert warm.mean_checkpoint == "b/best.safetensors" and "mean_checkpoint" in warm.declared
    assert warm.as_provenance()["mean_checkpoint"] == "b/best.safetensors"
    kwargs, owners = dict(model.model_kwargs), {}
    inject_warm_start(kwargs, model, frozenset({"mean_checkpoint", "depth"}), owners)
    assert kwargs == {"depth": 2} and owners == {}
