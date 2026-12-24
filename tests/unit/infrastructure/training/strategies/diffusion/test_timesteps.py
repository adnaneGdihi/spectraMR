"""The class surface: super()-using methods stay real defs; their bodies run in module functions."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    adversarial_step,
    critic,
    critic_alignment,
    initialise,
    prediction_type,
    schedule_binding,
    setup,
    timesteps,
)

_BOUND = [
    (schedule_binding, "_apply_builder_image_losses"),
    (schedule_binding, "_bind_generator_reverse_schedule"),
    (schedule_binding, "_bind_acquisition_table"),
    (schedule_binding, "get_noise_prediction"),
    (prediction_type, "applies_data_consistency_itself"),
    (prediction_type, "_declared_prediction_type"),
    (prediction_type, "_validate_prediction_type"),
    (prediction_type, "_sample_pixel_epsilon"),
    (prediction_type, "_is_latent_diffusion"),
    (prediction_type, "_cold_degradation_source"),
    (prediction_type, "_min_meaningful_timestep"),
    (timesteps, "_resolve_curriculum_once"),
    (timesteps, "_curriculum_timestep_cap"),
    (critic, "_adversarial_loss_computer"),
    (critic, "_fake_for_critic"),
    (critic, "_critic_conditioning"),
    (critic, "_wire_critic_smaps"),
    (critic, "_refuse_untrained_operators"),
    (critic_alignment, "_critic_for_domain"),
    (setup, "_setup_strategy_specific_components"),
    (setup, "_setup_prior_model"),
]
_STATIC = [
    (schedule_binding, "_generator_accepts_time"),
    (timesteps, "_curriculum_r_max"),
    (critic_alignment, "_align_for_critic"),
    (critic_alignment, "_critic_component_name"),
    (critic_alignment, "_critic_accepts_complex"),
]


@pytest.mark.parametrize(("module", "name"), _BOUND)
def test_methods_are_bound_module_functions(module, name) -> None:
    assert vars(DiffusionTrainingStrategy)[name] is getattr(module, name)


@pytest.mark.parametrize(("module", "name"), _STATIC)
def test_static_members_stay_static(module, name) -> None:
    bound = vars(DiffusionTrainingStrategy)[name]
    assert isinstance(bound, staticmethod) and bound.__func__ is getattr(module, name)


@pytest.mark.parametrize("name", ["__init__", "sample_timesteps", "q_sample", "train_step"])
def test_the_super_users_stay_real_defs_in_the_class_body(name) -> None:
    src = inspect.getsource(vars(DiffusionTrainingStrategy)[name])
    assert "super(" in src or "super()" in src


def test_the_parent_call_is_passed_in_lazily_so_a_stub_host_never_evaluates_it() -> None:
    stub = SimpleNamespace(
        num_timesteps=10,
        device="cpu",
        generator_model=SimpleNamespace(training=True),
        _resolve_curriculum_once=lambda: None,
        _curriculum_timestep_cap=lambda i: 10,
        _min_meaningful_timestep=lambda: 1,
        config=SimpleNamespace(training=SimpleNamespace(timestep_sampling_strategy="uniform")),
    )
    drawn = DiffusionTrainingStrategy.sample_timesteps(stub, 8, 0)
    assert drawn.shape == (8,)


def test_the_constructor_body_and_the_adversarial_step_live_in_their_modules() -> None:
    assert "refuse_output_range_clamp(self.config)" in inspect.getsource(initialise.initialise)
    assert "assemble_adversarial_step_configs" in inspect.getsource(adversarial_step)


def _old_weights(strategy: str, t_low: int, high: int):
    """The draw weights as the step rebuilt them before they were cached."""
    import torch

    t_range = torch.arange(t_low, high, dtype=torch.float32)
    if strategy == "importance":
        w = (float(high) - t_range) ** 2
    else:
        eps = timesteps._BALANCED_HIGH_T_UNIFORM_FLOOR
        shifted = t_range - t_low + 1.0
        w = (1.0 - eps) * (shifted / shifted.sum()) + eps * torch.full_like(
            shifted, 1.0 / shifted.numel()
        )
    return w / w.sum()


@pytest.mark.parametrize("strategy", ["importance", "balanced_high_t"])
def test_cached_draw_weights_give_the_draws_of_the_per_step_build(strategy) -> None:
    import torch

    caps = iter([20, 20, 35])
    stub = SimpleNamespace(
        num_timesteps=35,
        device=torch.device("cpu"),
        generator_model=SimpleNamespace(training=True),
        _resolve_curriculum_once=lambda: None,
        _curriculum_timestep_cap=lambda i: next(caps),
        _min_meaningful_timestep=lambda: 1,
        config=SimpleNamespace(training=SimpleNamespace(timestep_sampling_strategy=strategy)),
    )
    for high in (20, 20, 35):
        torch.manual_seed(7)
        drawn = DiffusionTrainingStrategy.sample_timesteps(stub, 64, 0)
        torch.manual_seed(7)
        expected = torch.multinomial(_old_weights(strategy, 1, high), 64, replacement=True) + 1
        assert torch.equal(drawn, expected.long())
    assert sorted(k[2] for k in stub._timestep_weight_cache) == [20, 35]
    from spectramr.infrastructure.physics.bounded_cache import BoundedLRUCache

    assert isinstance(stub._timestep_weight_cache, BoundedLRUCache)  # bounded, not a bare dict
