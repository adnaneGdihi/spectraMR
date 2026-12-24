"""The attention fact reads attention_plan's arguments, the declared name's registry facts and the plan."""

from __future__ import annotations

from types import SimpleNamespace as Ns

import pytest

from spectramr.infrastructure.validation.plan_facts.attention import (
    attention_fact,
    name_facts,
    plan_fact,
)


def _args(backbone="complex_unet", declared=None, pure=True, conv=False, out=8):
    return {
        "backbone_type": backbone,
        "declared": declared,
        "force_pure_kspace": pure,
        "use_complex_conv": conv,
        "out_channels": out,
    }


def test_an_arm_of_another_model_has_no_fact() -> None:
    assert attention_fact(Ns(model=Ns(model_type="unet"))) is None


def test_an_unreadable_arm_is_recorded_not_raised() -> None:
    fact = attention_fact(Ns(model=Ns(model_type="kspace_cold_diffusion")))
    assert fact is not None and fact.errors and fact.plan is None


def test_the_registry_facts_of_a_name() -> None:
    assert name_facts(None) is None
    spatial = name_facts("spatial")
    assert (spatial.registered, spatial.real, spatial.positions) == (True, True, {"up"})
    olmpa = name_facts("cross_contrast_olmpa")
    assert (olmpa.real, olmpa.positions, olmpa.builds_block) == (False, {"bottleneck"}, True)
    assert name_facts("SELF") == name_facts("SELF").__class__("SELF", False, False)


@pytest.mark.parametrize(
    ("args", "plan", "refused"),
    [
        (_args(), ("none", "default", "none", "none", False, "attention_type is none"), None),
        (_args(declared="dual_domain"), ("dual_domain", "declared", "dual_domain", "none", True, "built"), None),
        (_args(declared="self", out=2), ("self", "declared", "self", "none", False, "out_channels=2 < 4 (needs two or more complex coils)"), None),
        (_args(declared="bridge_only", out=2), None, "needs out_channels >= 4"),
        (_args(backbone="dit", declared="self"), None, "has no attention seam"),
    ],
    ids=["default", "declared", "narrow_recorded", "bridge_only_narrow", "seamless"],
)  # fmt: skip
def test_the_plan_is_attention_plans(args, plan, refused) -> None:
    fact = plan_fact(args)
    assert fact.plan == plan
    assert (fact.refusal is None) if refused is None else (refused in fact.refusal)
    assert (fact.backbone_type, fact.declared, fact.out_channels) == (
        args["backbone_type"],
        args["declared"],
        args["out_channels"],
    )
