"""Exact-type handler registry for ``model.initialization``."""

from __future__ import annotations

import pytest
from torch import nn

from spectramr.models.initialization.targets import (
    INIT_TARGETS,
    InitTarget,
    init_target,
    is_unregistered_subclass,
    register_init_target,
)
from spectramr.models.layers.complex_conv import (
    ComplexConv2d,
    ComplexConv2dReflectPad,
    ComplexConvTranspose2d,
)
from spectramr.models.layers.complex_layers import ComplexLinear


@pytest.mark.parametrize(
    ("module", "kind", "pair"),
    [
        (nn.Conv1d(1, 1, 1), "conv", False),
        (nn.Conv2d(1, 1, 1), "conv", False),
        (nn.Conv3d(1, 1, 1), "conv", False),
        (nn.ConvTranspose2d(1, 1, 1), "conv", False),
        (nn.Linear(1, 1), "linear", False),
        (ComplexConv2d(1, 1, 1), "conv", True),
        (ComplexConvTranspose2d(1, 1, 1), "conv", True),
        (ComplexLinear(1, 1), "linear", True),
    ],
)
def test_registered_layers(module: nn.Module, kind: str, pair: bool) -> None:
    target = init_target(module)
    assert target is not None and target.kind == kind and target.complex_pair is pair
    for name in target.weights:
        assert isinstance(getattr(module, name), nn.Parameter)


def test_lookup_is_exact_type_not_isinstance() -> None:
    class _Sub(nn.Conv2d):
        pass

    sub = _Sub(1, 1, 1)
    assert init_target(sub) is None
    assert is_unregistered_subclass(sub)
    assert init_target(nn.MultiheadAttention(4, 2).out_proj) is None


def test_a_composite_is_not_a_target_but_its_child_is() -> None:
    block = ComplexConv2dReflectPad(2, 2, 3, padding=1)
    assert init_target(block) is None and not is_unregistered_subclass(block)
    assert any(init_target(m) is not None for m in block.modules())


def test_re_registration_with_a_different_target_is_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_init_target(nn.Linear, InitTarget("conv", ("weight",), ("bias",), False))
    assert INIT_TARGETS[nn.Linear].kind == "linear"


def test_a_complex_pair_needs_two_weights() -> None:
    class _Odd(nn.Module):
        pass

    with pytest.raises(ValueError, match="exactly two"):
        register_init_target(_Odd, InitTarget("conv", ("weight",), (), complex_pair=True))
