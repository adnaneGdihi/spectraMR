"""XDiffusionTrainingStrategy lives in x_diffusion.py and binds the bodies of its two helper modules."""

from __future__ import annotations

import inspect

import torch

from spectramr.infrastructure.training.strategies.diffusion import (
    XDiffusionTrainingStrategy,
    x_diffusion,
    x_diffusion_conditioning,
    x_diffusion_objective,
)

_CONDITIONING = (
    "_setup_strategy_specific_components",
    "_refuse_unread_schedule_knobs",
    "_condition_embedding",
    "_resolve_cross_modal_config",
    "_setup_cross_modal_conditioning",
    "_resolve_condition_forward_kwarg",
)
_OBJECTIVE = ("_compute_losses_impl", "_validation_generator_forward")


def test_the_class_is_owned_by_its_own_module() -> None:
    assert XDiffusionTrainingStrategy.__module__ == x_diffusion.__name__


def test_bound_members_are_the_module_functions_and_stay_in_the_class_dict() -> None:
    for name in _CONDITIONING:
        assert vars(XDiffusionTrainingStrategy)[name] is getattr(x_diffusion_conditioning, name)
    for name in _OBJECTIVE:
        assert vars(XDiffusionTrainingStrategy)[name] is getattr(x_diffusion_objective, name)


def test_static_helpers_stay_callable_on_the_class_and_the_instance() -> None:
    t = torch.arange(4, dtype=torch.float32)
    alpha = XDiffusionTrainingStrategy._cosine_alpha_bar(t, 10)
    stub = object.__new__(XDiffusionTrainingStrategy)
    assert torch.equal(stub._cosine_alpha_bar(t, 10), alpha)
    block = XDiffusionTrainingStrategy._cross_modal_block
    assert isinstance(
        inspect.getattr_static(XDiffusionTrainingStrategy, "_cross_modal_block"), staticmethod
    )
    assert callable(block)


def test_getsource_of_a_bound_member_is_the_real_body() -> None:
    src = inspect.getsource(XDiffusionTrainingStrategy._compute_losses_impl)
    assert "def _compute_losses_impl(" in src
    assert "def _validation_generator_forward(" in inspect.getsource(x_diffusion_objective)
