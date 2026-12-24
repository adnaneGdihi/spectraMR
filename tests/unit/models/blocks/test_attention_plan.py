"""Tests for ``attention_plan``: one planted case per refusal shape, the default and the bridge."""

import pytest
from torch import nn

from spectramr.models.blocks import kspace_attention_registry as reg
from spectramr.models.blocks.attention_plan import (
    ATTENTION_SEAM,
    SEAM_NONE,
    AttentionPlan,
    AttentionRefusal,
    attention_plan,
    attention_seam,
    attention_sites,
    fourier_bridge_built,
)

pytestmark = pytest.mark.unit


def _plan(backbone="complex_unet", declared=None, *, pure=True, complex_conv=False, out=8):
    return attention_plan(
        backbone, declared, force_pure_kspace=pure, use_complex_conv=complex_conv, out_channels=out
    )


def _refused(plan, fragment: str) -> None:
    assert isinstance(plan, AttentionRefusal), plan
    assert fragment in plan.reason


# ---------------------------------------------------------------- refusals (planted)
def test_an_unknown_name_is_refused():
    _refused(_plan(declared="multi_contrast_kspace"), "is unknown")


def test_a_name_is_matched_exactly_not_case_folded():
    _refused(_plan(declared="Self"), "is unknown")


@pytest.mark.parametrize(
    ("backbone", "pure"),
    [
        ("swin_diff_rec", False),
        ("diff_varnet", False),
        ("nafnet", False),
        ("sense_combined_unet", False),
        ("reference_guided_unet", False),  # absent from the table: fails closed
        ("unet", True),  # PureKSpaceUNet
    ],
)
def test_a_backbone_without_a_seam_refuses_attention(backbone, pure):
    _refused(_plan(backbone, "self", pure=pure), "has no attention seam")
    assert isinstance(_plan(backbone, "none", pure=pure), AttentionPlan)


@pytest.mark.parametrize("name", ["self", "dual_domain", "kan_dual_domain", "bridge_only"])
def test_the_real_unet_refuses_outside_its_vocabulary(name):
    _refused(_plan("unet", name, pure=False), "ConfigurableResidualBlock) builds only")


@pytest.mark.parametrize(("backbone", "complex_conv"), [("complex_unet", False), ("unet", True)])
def test_a_half_registered_name_is_refused_on_the_complex_seam(backbone, complex_conv):
    _refused(
        _plan(backbone, "spatial", pure=False, complex_conv=complex_conv),
        "registered only at ['up']",
    )


def test_a_planted_down_only_name_is_refused(monkeypatch):
    planted = reg.KSpaceAttentionEntry(
        "planted",
        lambda s, k: nn.Identity(),
        frozenset(),
        frozenset({"down"}),
        frozenset({"kspace"}),
    )
    monkeypatch.setitem(reg._REGISTRY, "planted", planted)
    _refused(_plan(declared="planted"), "registered only at ['down']")


@pytest.mark.parametrize("out", [1, 2, 3])
def test_bridge_only_below_four_channels_is_refused(out):
    _refused(_plan(declared="bridge_only", out=out), "needs out_channels >= 4")


# ---------------------------------------------------------------- what is planned
def test_the_default_is_none_and_only_when_undeclared():
    for backbone in [*ATTENTION_SEAM, "dit", "swin_diff_rec"]:
        plan = _plan(backbone, None, pure=False)
        assert plan == AttentionPlan("none", "default", "none", "none", False, plan.bridge_reason)
        assert _plan(backbone, "none", pure=False).source == "declared"
    assert _plan(declared="self").source == "declared"


@pytest.mark.parametrize(
    ("backbone", "declared", "complex_conv", "block", "bottleneck"),
    [
        ("complex_unet", "kan_dual_domain", False, "kan_dual_domain", "none"),
        ("complex_unet", "cross_contrast_olmpa", False, "none", "cross_contrast_olmpa"),
        ("complex_unet", "bridge_only", False, "none", "none"),
        ("unet", "channel", False, "channel", "none"),
        ("unet", "spatial", False, "spatial", "none"),
        ("unet", "self", True, "self", "none"),
    ],
)
def test_each_seam_plans_its_sites(backbone, declared, complex_conv, block, bottleneck):
    plan = _plan(backbone, declared, pure=False, complex_conv=complex_conv)
    assert (plan.attention, plan.block, plan.bottleneck) == (declared, block, bottleneck)


@pytest.mark.parametrize("out", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("name", sorted(reg.registered_kspace_attention() - {"spatial"}))
def test_the_bridge_is_built_iff_attention_and_two_complex_coils(name, out):
    plan = _plan(declared=name, out=out)
    if isinstance(plan, AttentionRefusal):
        assert name == "bridge_only" and out < 4
        return
    assert plan.bridge is (name != "none" and out >= 4)
    assert (plan.bridge_reason == "built") is plan.bridge


def test_a_network_outside_a_bridge_plans_no_bridge():
    plan = _plan(declared="dual_domain", out=None)
    assert isinstance(plan, AttentionPlan) and not plan.bridge
    assert plan.bridge_reason == "no Fourier bridge"


@pytest.mark.parametrize(
    ("backbone", "pure", "out"),
    [("complex_unet", True, None), ("dit", False, None), ("unet", True, 8), ("unet", True, None)],
    ids=["bare_complex_unet", "seamless_no_width", "pure_kspace_unet", "pure_kspace_unet_bare"],
)
def test_bridge_only_without_a_fourier_bridge_is_refused(backbone, pure, out):
    _refused(_plan(backbone, "bridge_only", pure=pure, out=out), "has no Fourier bridge")


def test_pure_kspace_unet_has_no_fourier_bridge():
    plan = _plan("unet", "none", pure=True, out=8)
    assert plan.bridge_reason == "no Fourier bridge" and not plan.bridge
    assert not fourier_bridge_built("unet", force_pure_kspace=True)
    assert fourier_bridge_built("unet", force_pure_kspace=False)
    assert fourier_bridge_built("dit", force_pure_kspace=True)


@pytest.mark.parametrize("backbone", ["dit", "swin_diff_rec", "sense_combined_unet"])
def test_bridge_only_on_a_seamless_backbone_builds_only_the_bridge(backbone):
    plan = _plan(backbone, "bridge_only", pure=False, out=8)
    assert (plan.block, plan.bottleneck, plan.bridge) == ("none", "none", True)
    _refused(_plan(backbone, "bridge_only", pure=False, out=2), "needs out_channels >= 4")
    _refused(_plan(backbone, "self", pure=False, out=8), "has no attention seam")


def test_attention_sites_do_not_judge_the_bridge():
    kw = {"force_pure_kspace": True, "use_complex_conv": False}
    assert attention_sites("unet", "bridge_only", **kw) == ("none", "none")
    assert attention_sites("complex_unet", "bridge_only", **kw) == ("none", "none")
    assert isinstance(attention_sites("complex_unet", "nope", **kw), AttentionRefusal)


def test_the_seam_table_is_positive():
    assert attention_seam("unet", force_pure_kspace=False, use_complex_conv=False) == "real"
    assert attention_seam("unet", force_pure_kspace=False, use_complex_conv=True) == "complex"
    assert attention_seam("unet", force_pure_kspace=True, use_complex_conv=True) == SEAM_NONE
    assert attention_seam("complex_unet", force_pure_kspace=False, use_complex_conv=False) == (
        "complex"
    )
    assert attention_seam(
        "a_backbone_nobody_listed", force_pure_kspace=False, use_complex_conv=False
    ) == (SEAM_NONE)
