"""``inject_diffusion_kwargs`` forwards the declared ``training.diffusion`` knobs."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.builders.generator_kwargs_diffusion import inject_diffusion_kwargs
from spectramr.infrastructure.builders.generator_kwargs_sweep import apply_model_field_sweep


def _contract(*names: str) -> SimpleNamespace:
    return SimpleNamespace(accepted=frozenset(names), accepts_var_kwargs=False)


def _config(**diffusion) -> SimpleNamespace:
    return SimpleNamespace(training=SimpleNamespace(diffusion=SimpleNamespace(**diffusion)))


def test_horizon_and_steps_reach_a_generator_that_names_them():
    kwargs, owners = {"timesteps": 5}, {}
    config = _config(timesteps=40, sampling_steps=8)
    inject_diffusion_kwargs(config, kwargs, _contract("num_timesteps", "sampling_steps"), owners)
    assert kwargs == {"num_timesteps": 40, "sampling_steps": 8}
    assert owners["timesteps"] == "training.diffusion.timesteps"


def test_unnamed_knobs_are_left_alone():
    kwargs: dict = {}
    inject_diffusion_kwargs(_config(timesteps=40, sampling_steps=8), kwargs, _contract(), {})
    assert kwargs == {}


def test_sweep_strips_channels_and_snapshots_declared_keys():
    resolved = apply_model_field_sweep({"in_channels": 2, "depth": 3}, SimpleNamespace())
    assert resolved.kwargs == {"depth": 3} and resolved.declared_keys == {"depth"}
