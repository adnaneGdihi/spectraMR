"""``base.train_step`` runs ``_prepare_model_input`` exactly when the class declares it does."""

import types

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)


class _PreparedError(Exception):
    pass


def _run_train_step(cls) -> None:
    st = object.__new__(cls)
    st.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_type="configurable_unet", in_channels=2, out_channels=2),
        training=types.SimpleNamespace(strategy_class=None),
    )
    st.adapter_chains = {}
    st.env = types.SimpleNamespace(discriminator=None, generator=nn.Conv2d(2, 2, 1), opt_g=None)
    st.device = torch.device("cpu")

    def _prepare(x):
        raise _PreparedError

    st._prepare_model_input = _prepare
    inp = torch.rand(1, 2, 8, 8)
    st.train_step((inp, inp), epoch=0, input_batch=inp, target_batch=inp, iteration=1)


def test_train_step_prepares_by_default():
    with pytest.raises(_PreparedError):
        _run_train_step(ReconstructionTrainingStrategy)


def test_train_step_skips_preparation_when_the_class_declares_it_does_not_prepare():
    class _Raw(ReconstructionTrainingStrategy):
        prepares_model_input = False

    try:
        _run_train_step(_Raw)
    except _PreparedError:
        pytest.fail("train_step prepared the input of a class declaring prepares_model_input=False")
    except Exception:
        pass


def test_input_contract_guard_fires_on_the_training_forward_only(monkeypatch):
    import spectramr.models.registry as registry
    from spectramr.infrastructure.validation import dimension_contract as dc

    def _violated(x, caps, where):
        raise dc.DimensionContractError(where=where, got="x", expected="y")

    monkeypatch.setattr(dc, "resolve_contract_mode", lambda: "enforce")
    monkeypatch.setattr(dc, "assert_input_contract", _violated)
    monkeypatch.setattr(registry, "get_model_capabilities", lambda _t: object())
    st = object.__new__(ReconstructionTrainingStrategy)
    st.config = types.SimpleNamespace(model=types.SimpleNamespace(model_type="unet_recon"))
    st.env = types.SimpleNamespace(generator=nn.Conv2d(1, 1, 1))
    st._ensure_input_contract_guard()
    x = torch.rand(1, 1, 4, 4)
    st.env.generator.eval()
    st.env.generator(x)
    st.env.generator.train()
    with pytest.raises(dc.DimensionContractError):
        st.env.generator(x)
