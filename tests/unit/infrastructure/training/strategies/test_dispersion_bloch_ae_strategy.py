"""DispersionBlochAEStrategy loss ownership (#1710)."""

from __future__ import annotations

import types

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.dispersion_bloch_ae_strategy import (
    DispersionBlochAEStrategy,
)
from spectramr.models.losses.image.multifield_data_consistency import (
    MultiFieldDataConsistency,
)
from tests.utils.weight_table_stub import weight_table


def _strategy_with_declared(env_losses: dict) -> DispersionBlochAEStrategy:
    st = object.__new__(DispersionBlochAEStrategy)
    st.loop_state = LoopState()
    st.env = types.SimpleNamespace(losses=env_losses)
    st._loss_weight_table = weight_table(dict.fromkeys(env_losses, 1.0))
    return st


def test_the_inline_physics_terms_are_declared():
    assert DispersionBlochAEStrategy.inline_losses == frozenset(
        {"multifield_data_consistency", "dispersion_monotonicity"}
    )
    assert DispersionBlochAEStrategy.folds_image_losses is True


def test_a_declared_data_consistency_entry_is_not_folded_a_second_time():
    """dlbae_brain_5field declares ``multifield_data_consistency`` in
    ``image_losses`` while the strategy already computes it inline at
    ``data_consistency_weight``; folding it again trained the term at 2x."""
    st = _strategy_with_declared({"multifield_data_consistency": MultiFieldDataConsistency()})
    pred = torch.rand(2, 5, 8, 8)
    target = torch.rand(2, 5, 8, 8)
    assert st._apply_builder_image_losses(pred, target, {}) is None


def test_other_declared_image_losses_are_still_folded():
    st = _strategy_with_declared({"l1_extra": torch.nn.L1Loss()})
    pred = torch.zeros(2, 5, 8, 8)
    target = torch.ones(2, 5, 8, 8)
    folded = st._apply_builder_image_losses(pred, target, {})
    assert folded is not None and float(folded) > 0


def _bound(
    monkeypatch, declared: dict, block: dict, entries: dict | None = None
) -> DispersionBlochAEStrategy:
    import torch

    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema
    from spectramr.infrastructure.training.strategies import dispersion_bloch_ae_strategy as mod

    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: declared)
    st = object.__new__(DispersionBlochAEStrategy)
    st.loop_state = LoopState()
    st._verify_strategy_config = lambda: None
    st.device = torch.device("cpu")
    listed = [
        LossComponentConfig(name=n, weight=1.0, kwargs=k) for n, k in (entries or {}).items()
    ]
    st.config = types.SimpleNamespace(
        training=types.SimpleNamespace(dispersion_bloch_ae=types.SimpleNamespace(**block)),
        losses=LossConfigSchema(policy={"output_domain": "image"}, image_losses=listed),
    )
    st._setup_strategy_specific_components()
    return st


def test_a_declared_losses_weight_wins_over_the_block_weight(monkeypatch):
    st = _bound(
        monkeypatch,
        {"multifield_data_consistency": 0.5},
        {"data_consistency_weight": 1.0, "monotonicity_weight": 0.25},
    )
    assert (st._dlbae_dc_weight, st._dlbae_mono_weight) == (0.5, 0.25)  # mono has no losses.* entry


def test_the_block_weight_stands_without_a_declared_entry(monkeypatch):
    st = _bound(monkeypatch, {}, {"data_consistency_weight": 2.0, "monotonicity_weight": 0.0})
    assert (st._dlbae_dc_weight, st._dlbae_mono_weight) == (2.0, 0.0)


def test_entry_kwargs_reach_the_two_physics_losses(monkeypatch):
    assert DispersionBlochAEStrategy.routed_loss_kwargs == frozenset(
        {"multifield_data_consistency", "dispersion_monotonicity"}
    )
    st = _bound(
        monkeypatch,
        {},
        {},
        entries={
            "multifield_data_consistency": {"reduction_p": 2},
            "dispersion_monotonicity": {"tolerance": 1e-3, "squared": True},
        },
    )
    assert st._dlbae_data_consistency.reduction_p == 2
    assert (st._dlbae_monotonicity.tolerance, st._dlbae_monotonicity.squared) == (1e-3, True)
    assert _bound(monkeypatch, {}, {})._dlbae_data_consistency.reduction_p == 1


def test_unknown_monotonicity_entry_kwarg_raises(monkeypatch):
    import pytest

    with pytest.raises(Exception, match="bogus"):
        _bound(monkeypatch, {}, {}, entries={"dispersion_monotonicity": {"bogus": 1}})
