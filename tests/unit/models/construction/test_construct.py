"""A model is built from its registered name with the arguments its constructor takes."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.models.construction.construct import construct_discriminator, construct_generator
from spectramr.models.construction.lookup import generator_class
from spectramr.models.errors import ModelCreationError
from spectramr.models.registry import MODEL_REGISTRY


class _Recorder(nn.Module):
    """Declares an int, a list and an unannotated parameter, and keeps what it was given."""

    def __init__(
        self, in_channels: int = 1, features: int = 64, widths: list[int] | None = None, num_heads=1
    ):
        super().__init__()
        self.seen = {"in_channels": in_channels, "features": features, "num_heads": num_heads}


class _Widths(nn.Module):
    def __init__(self, features: list[int] | tuple[int, ...] = (8,)):
        super().__init__()
        self.features = features


@pytest.fixture
def register(monkeypatch):
    def add(cls: type, role: str = "generator") -> str:
        monkeypatch.setitem(MODEL_REGISTRY, "stub", {"class": cls, "role": role})
        return "stub"

    return add


@pytest.mark.parametrize("construct", [construct_generator, construct_discriminator])
def test_an_unknown_name_raises(construct) -> None:
    with pytest.raises(ModelCreationError, match="not registered"):
        construct("no_such_model_type")


def test_a_discriminator_is_not_built_as_a_generator() -> None:
    with pytest.raises(ModelCreationError, match="not registered"):
        construct_generator("patchgan")


def test_an_injected_argument_the_constructor_does_not_take_is_dropped(register) -> None:
    assert construct_generator(register(_Recorder), out_channels=2).seen["in_channels"] == 1


def test_a_declared_argument_the_constructor_does_not_take_raises(register) -> None:
    with pytest.raises(TypeError, match="typo"):
        construct_generator(register(_Recorder), typo=2, _declared_keys=frozenset({"typo"}))


def test_a_one_element_list_is_read_as_the_int_the_constructor_takes(register) -> None:
    seen = construct_generator(register(_Recorder), features=[128], num_heads=(4,)).seen
    assert (seen["features"], seen["num_heads"]) == (128, 4)


def test_a_longer_list_for_an_int_raises(register) -> None:
    """A five-level U-Net written for an int-width model once built a 32-channel block."""
    with pytest.raises(TypeError, match="discard 4 element"):
        construct_generator(register(_Recorder), features=[32, 64, 128, 256, 512])


def test_a_list_is_kept_where_the_constructor_takes_one(register) -> None:
    assert construct_generator(register(_Widths), features=[32]).features == [32]


def test_a_longer_list_is_kept_without_an_annotation(register) -> None:
    assert construct_generator(register(_Recorder), num_heads=[2, 4]).seen["num_heads"] == [2, 4]


def test_a_discriminator_is_built_with_the_arguments_it_declares(register) -> None:
    model = construct_discriminator(register(_Recorder, "discriminator"), in_channels=3, unread=1)
    assert model.seen["in_channels"] == 3


def test_enhanced_deep_unet_builds_the_configurable_unet():
    # Meta device: construction only, no weights allocated.
    from spectramr.models.reconstruction.unet import UNet

    with torch.device("meta"):
        model = construct_generator(
            "enhanced_deep_unet",
            in_channels=1,
            out_channels=1,
            model_channels=16,
            channel_mult=(1, 2),
        )
    assert type(model) is UNet
    assert model.features == (16, 32)
    assert model.config.use_dense_skip and model.config.dropout == 0.1


def test_symbolic_regression_builds_the_symbolic_head():
    """``symbolic_regression`` built the U-Net wrapper, dropping exp118's head kwargs (#977)."""
    from spectramr.models.generators.symbolic_regression import SymbolicRegressionGenerator
    from spectramr.models.generators.symbolic_regression_wrapper import (
        SymbolicRegressionWrapper,
    )

    assert generator_class("symbolic_regression") is SymbolicRegressionGenerator
    assert generator_class("symbolic_regression_wrapper") is SymbolicRegressionWrapper
    with torch.device("meta"):
        model = construct_generator(
            "symbolic_regression",
            in_channels=1,
            out_channels=1,
            feature_dim=8,
            num_symbolic_terms=3,
            constraints={
                "dimensional_consistency": True,
                "units": {"T2": "time", "TE": "time", "M0": "magnetization"},
            },
            allowed_operators=["exp", "add", "mul", "div", "neg"],
        )
    assert model.symbolic_head.num_terms == 3
    assert model.intro.out_channels == 8


class TestDeclaredKeysReachAWrapperThatNamesThem:
    """A wrapper forwarding to an inner backbone needs the arm's pre-sweep key set."""

    @pytest.fixture
    def registered(self):
        from spectramr.models.registry import MODEL_REGISTRY

        class _Wrapper(nn.Module):
            def __init__(self, in_channels=1, out_channels=1, _declared_keys=None, **kwargs):
                super().__init__()
                self.declared = _declared_keys

        class _Plain(nn.Module):
            def __init__(self, in_channels=1, out_channels=1, **kwargs):
                super().__init__()
                self.seen = kwargs

        MODEL_REGISTRY["stub_wrapper"] = {"class": _Wrapper, "training_mode": "reconstruction"}
        MODEL_REGISTRY["stub_plain"] = {"class": _Plain, "training_mode": "reconstruction"}
        try:
            yield
        finally:
            MODEL_REGISTRY.pop("stub_wrapper", None)
            MODEL_REGISTRY.pop("stub_plain", None)

    def test_named_parameter_receives_the_set(self, registered) -> None:
        model = construct_generator(
            "stub_wrapper", in_channels=1, out_channels=1, _declared_keys=frozenset({"k"}), k=1
        )
        assert model.declared == frozenset({"k"})

    def test_var_keyword_constructor_does_not_receive_it(self, registered) -> None:
        model = construct_generator(
            "stub_plain", in_channels=1, out_channels=1, _declared_keys=frozenset({"k"}), k=1
        )
        assert "_declared_keys" not in model.seen
