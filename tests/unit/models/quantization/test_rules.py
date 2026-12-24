"""SPEC-LIFECYCLE-001 Q2: rule resolution (prototype, strict xfail)."""

from typing import ClassVar

import pytest
from torch import nn

from spectramr.models.quantization import rules


class _Dc(nn.Module):
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)


def _toy() -> nn.Module:
    return nn.ModuleDict(
        {
            "conv": nn.Conv2d(1, 4, 3),
            "up": nn.ConvTranspose2d(4, 2, 2),
            "fc": nn.Linear(2, 2),
            "bn": nn.BatchNorm2d(2),
            "sm": nn.Softmax(dim=1),
        }
    )


def test_the_builtin_rules_are_registered_at_import() -> None:
    # Was: "starts empty" while a prototype; the built-ins register on package import.
    assert {nn.Conv2d, nn.Linear, nn.ConvTranspose2d} <= set(rules.QUANT_RULES)


def test_register_quant_rule_registers_a_factory() -> None:
    from spectramr.models.quantization.types import LayerQuantRule

    class _Custom(nn.Module):
        pass

    @rules.register_quant_rule(_Custom)
    def _rule() -> LayerQuantRule:
        return LayerQuantRule(weight_axis=0)

    try:
        assert rules.QUANT_RULES[_Custom] is _rule
        with pytest.raises(ValueError, match="already registered"):
            rules.register_quant_rule(_Custom)(_rule)
    finally:
        rules.QUANT_RULES.pop(_Custom, None)


def test_conv_and_linear_are_per_output_channel_convtranspose_axis_1_acts_per_tensor() -> None:
    got = rules.resolve_rules(_toy()).rules
    assert got["conv"].weight_axis == 0 and got["fc"].weight_axis == 0
    assert got["up"].weight_axis == 1  # not axis 0: ConvTranspose stores (in, out, ...)
    assert {r.act for r in got.values()} == {"per_tensor"}


def test_norms_and_softmax_are_listed_never_dropped_silently() -> None:
    res = rules.resolve_rules(_toy())
    assert {"bn", "sm"} <= set(res.unquantized) and all(res.unquantized.values())
    assert set(res.rules) | set(res.unquantized) >= {"conv", "up", "fc", "bn", "sm"}


def test_a_physics_module_gets_no_rule_and_is_listed_as_physics() -> None:
    res = rules.resolve_rules(nn.ModuleDict({"dc": _Dc(), "body": nn.Conv2d(1, 1, 1)}))
    assert "dc.conv" not in res.rules and "physics" in res.unquantized["dc.conv"]
    assert "body" in res.rules
