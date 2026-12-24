"""Tests for the shared pre_model / pre_loss_target application (train and validation)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.adapters import AdaptersConfigSchema
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    AdapterChainBuilder,
    PostModelContext,
    apply_post_model,
    apply_pre_loss_target,
    apply_pre_model,
)


def test_apply_pre_model_is_identity_without_a_chain() -> None:
    x = torch.zeros(1, 1, 2, 2)
    assert apply_pre_model({"pre_model": []}, x) is x


def test_apply_pre_model_applies_the_chain_to_the_input_only() -> None:
    chains = {"pre_model": [lambda t: t + 1.0, lambda t: t * 2.0]}
    out = apply_pre_model(chains, torch.zeros(2))
    assert torch.equal(out, torch.full((2,), 2.0))


def test_apply_pre_loss_target_applies_its_own_chain_only() -> None:
    chains = {"pre_model": [lambda t: t + 100.0], "pre_loss_target": [lambda t: t * 3.0]}
    assert torch.equal(apply_pre_loss_target(chains, torch.ones(2)), torch.full((2,), 3.0))


def test_none_passes_through_both_hooks() -> None:
    chains = {"pre_model": [lambda t: t + 1.0], "pre_loss_target": [lambda t: t + 1.0]}
    assert apply_pre_model(chains, None) is None
    assert apply_pre_loss_target(chains, None) is None


class _Step:
    def __init__(self, name: str) -> None:
        self.name = name
        self.enabled = True

    def model_dump(self) -> dict:
        return {"name": self.name, "enabled": True}


def _cfg(**hooks: list[str]) -> SimpleNamespace:
    return SimpleNamespace(**{h: [_Step(n) for n in names] for h, names in hooks.items()})


def test_builder_refuses_an_adapter_at_a_hook_it_does_not_declare() -> None:
    # unflatten_1d_to_spatial is post_model-only; declaring it on pre_loss_target must raise.
    with pytest.raises(ValueError, match="not allowed at hook 'pre_loss_target'"):
        AdapterChainBuilder(_cfg(pre_loss_target=["unflatten_1d_to_spatial"])).build()


def test_builder_accepts_the_rank_and_channel_steps_at_pre_loss_target() -> None:
    chains = AdapterChainBuilder(
        _cfg(pre_loss_target=["flatten_spatial_to_1d", "complex_to_real_imag_interleave"])
    ).build()
    assert [type(a).__name__ for a in chains["pre_loss_target"]] == [
        "FlattenSpatialTo1D",
        "ComplexToRealImagInterleave",
    ]
    assert chains["pre_model"] == []


def test_apply_post_model_gathers_with_the_depth_from_the_context() -> None:
    chains = AdapterChainBuilder(
        AdaptersConfigSchema(
            pre_model=[{"name": "slice_3d_to_2d"}], post_model=[{"name": "gather_2d_to_3d"}]
        )
    ).build()
    x = torch.randn(2, 1, 3, 4, 5)
    sliced = apply_pre_model(chains, x)
    out = apply_post_model(chains, sliced, PostModelContext(input_shape=tuple(x.shape)))
    assert torch.equal(out, x)


def test_apply_post_model_raises_when_the_context_lacks_the_shape() -> None:
    chains = AdapterChainBuilder(
        AdaptersConfigSchema(post_model=[{"name": "gather_2d_to_3d"}])
    ).build()
    with pytest.raises(ValueError, match="input_shape"):
        apply_post_model(chains, torch.zeros(6, 1, 4, 5), PostModelContext())


def test_apply_post_model_is_identity_without_a_chain() -> None:
    x = torch.zeros(1, 1, 2, 2)
    assert apply_post_model({"post_model": []}, x, PostModelContext()) is x


def test_apply_adapters_refuses_post_model_on_both_strategy_bases() -> None:
    """The generic hook runner cannot supply a post_model step's batch shapes."""
    from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    chains = {"post_model": [lambda t: t]}
    for base in (BaseTrainingStrategy, BaseInferenceStrategy):
        holder = SimpleNamespace(adapter_chains=chains)
        with pytest.raises(ValueError, match="apply_post_model"):
            base.apply_adapters(holder, "post_model", torch.zeros(1))
        assert base.apply_adapters(SimpleNamespace(adapter_chains={}), "post_model", 1) == 1


@pytest.mark.parametrize(
    ("steps", "domain"),
    [
        ([], None),
        (["fft_image_to_kspace"], "kspace"),
        (["fft_image_to_kspace", "kspace_to_real_imag_interleave"], "kspace"),
        (["fft_image_to_kspace", "ifft_kspace_to_image", "magnitude_from_complex"], "image"),
        (["slice_3d_to_2d"], None),
    ],
    ids=["empty", "fft", "fft_then_same_domain", "round_trip_to_magnitude", "spatial_only"],
)
def test_declared_chain_domain_is_the_last_domain_change(steps, domain) -> None:
    from spectramr.infrastructure.builders.leaf.adapter_builders import declared_chain_domain

    cfg = AdaptersConfigSchema(pre_loss_target=[{"name": name} for name in steps])
    assert declared_chain_domain(cfg, "pre_loss_target") == domain
    assert declared_chain_domain(None, "pre_loss_target") is None
