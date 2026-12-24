"""Planted Python mutants for test_bend_attention_selection: one per route of attention_plan.

Each entry is ``(attribute of models/blocks/attention_plan, factory of its replacement)``;
the test monkeypatches the attribute and asserts the differential disagrees.
"""

from __future__ import annotations

from dataclasses import replace

from spectramr.models.blocks import attention_plan as ap
from spectramr.models.blocks import kspace_attention_registry as reg


def _wrap(when, then):
    real = ap.attention_plan

    def plan(backbone_type, declared, **kw):
        a = dict(backbone_type=backbone_type, declared=declared, **kw)
        return then(real, a) if when(a) else real(**a)

    return plan


def _seam(rule):
    return lambda: {**ap.ATTENTION_SEAM, "unet": rule}


def _sites(when, then):
    real = ap._sites

    def sites(name, seam, backbone_type):
        return then(name) if when(name, seam) else real(name, seam, backbone_type)

    return sites


def _pos(name: str) -> frozenset[str]:
    return reg.kspace_attention_entry(name).positions


_N, _C, _R = ap.SEAM_NONE, ap.SEAM_COMPLEX, ap.SEAM_REAL
MUTANTS = {
    "unknown_falls_to_none": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] not in reg.registered_kspace_attention() | {None},
        lambda real, a: real(**{**a, "declared": None}))),
    "case_folded_name": ("attention_plan", lambda: _wrap(
        lambda a: isinstance(a["declared"], str), lambda real, a: real(**{**a, "declared": a["declared"].lower()}))),
    "unlisted_backbone_gets_complex_seam": ("attention_seam", lambda: lambda b, **kw: (
        ap.ATTENTION_SEAM[b](bool(kw["force_pure_kspace"]), bool(kw["use_complex_conv"])) if b in ap.ATTENTION_SEAM else _C)),
    "pure_unet_keeps_its_seam": ("ATTENTION_SEAM", _seam(lambda p, c: _C if c else _R)),
    "complex_conv_ignored": ("ATTENTION_SEAM", _seam(lambda p, c: _N if p else _R)),
    "real_vocabulary_unchecked": ("_sites", lambda: _sites(lambda n, s: s == _R, lambda n: (n, "none"))),
    "half_registered_admitted": ("_sites", lambda: _sites(
        lambda n, s: s == _C and _pos(n) == {"up"}, lambda n: (n, "none"))),
    "bottleneck_built_in_blocks": ("_sites", lambda: _sites(
        lambda n, s: s == _C and _pos(n) == {"bottleneck"}, lambda n: (n, "none"))),
    "builds_block_ignored": ("_sites", lambda: _sites(
        lambda n, s: s == _C and n == "bridge_only", lambda n: (n, "none"))),
    "default_is_self": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] is None, lambda real, a: _as(real(**{**a, "declared": "self"}), "default"))),
    "declared_none_recorded_as_default": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] == "none", lambda real, a: _as(real(**a), "default"))),
    "bridge_threshold_two": ("BRIDGE_MIN_OUT_CHANNELS", lambda: 2),
    "bridge_threshold_eight": ("BRIDGE_MIN_OUT_CHANNELS", lambda: 8),
    "none_builds_bridge": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] in (None, "none") and (a["out_channels"] or 0) >= 4,
        lambda real, a: _bridged(real(**a), True))),
    "no_fourier_bridge_builds_bridge": ("attention_plan", lambda: _wrap(
        lambda a: a["out_channels"] is None, lambda real, a: _bridged(real(**a), True))),
    "narrow_bridge_only_recorded": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] == "bridge_only" and a["out_channels"] in (1, 2, 3),
        lambda real, a: real(**{**a, "out_channels": None}))),
    "narrow_attention_refused": ("attention_plan", lambda: _wrap(
        lambda a: a["out_channels"] in (1, 2, 3) and a["declared"] not in (None, "none"),
        lambda real, a: ap.AttentionRefusal(str(a["declared"]), "builds only the bridge attention"))),
    "bridge_only_outside_admitted": ("attention_plan", lambda: _wrap(
        lambda a: a["declared"] == "bridge_only" and not _bridged_arm(a),
        lambda real, a: ap.AttentionPlan("bridge_only", "declared", "none", "none", False, "no Fourier bridge"))),
    "pure_unet_has_a_bridge": ("fourier_bridge_built", lambda: lambda b, **kw: True),
    "seamless_bridge_only_refused": ("_sites", lambda: _sites(
        lambda n, s: s == _N and n == "bridge_only", lambda n: "it has no attention seam")),
}  # fmt: skip


def _bridged_arm(a) -> bool:
    pure_unet = a["backbone_type"] == "unet" and bool(a["force_pure_kspace"])
    return a["out_channels"] is not None and not pure_unet


def _as(p, source):
    return replace(p, source=source) if isinstance(p, ap.AttentionPlan) else p


def _bridged(p, built):
    return replace(p, bridge=built, bridge_reason="built") if isinstance(p, ap.AttentionPlan) else p


LAW_SET = "construct/attention_selection"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # C8: attention_plan.
    # A bottleneck-only none would build a module; no live name has that shape.
    "bottleneck_none_builds_a_module": (
        "model_is_spec",
        "At{Off{}, module(k, True{})}",
        "At{Off{}, On{}}",
    ),
    # Article 6: a declared name falls through to the default.
    "declared_falls_to_none": (
        "declared_attention_is_built",
        "      planned(Declared{}, n, seam(b, pure, cc), reach(b, pure, wd))",
        "      planned(Declared{}, none_name(), seam(b, pure, cc), reach(b, pure, wd))",
    ),
    "bottleneck_built_in_blocks": (
        "declared_attention_is_built",
        "At{Off{}, module(k, True{})}",
        "At{module(k, True{}), Off{}}",
    ),
    "builds_block_ignored": (
        "declared_attention_is_built",
        "    case Plain{}:\n      built(builds)",
        "    case Plain{}:\n      On{}",
    ),
    "unknown_falls_to_default": (
        "unknown_attention_refused",
        "    case Unregistered{}:\n      Refused{Unknown{}}",
        "    case Unregistered{}:\n"
        "      planned(Default{}, none_name(), seam(b, pure, cc), reach(b, pure, wd))",
    ),
    # The negative seam list before the ruling: an unlisted backbone failed open.
    "unlisted_backbone_gets_complex_seam": (
        "seamless_backbone_refuses_attention",
        "    case OtherBackbone{}:\n      NoSeam{}",
        "    case OtherBackbone{}:\n      ComplexSeam{}",
    ),
    "pure_unet_keeps_its_seam": (
        "seamless_backbone_refuses_attention",
        "        case True{}:\n          NoSeam{}",
        "        case True{}:\n          RealSeam{}",
    ),
    "seamless_drops_attention": (
        "seamless_backbone_refuses_attention",
        "        case Plain{}:\n          Cannot{NoAttentionSeam{}}",
        "        case Plain{}:\n          At{Off{}, Off{}}",
    ),
    "real_vocabulary_unchecked": (
        "real_unet_builds_only_its_vocabulary",
        "          Cannot{NotRealVocabulary{}}",
        "          At{module(k, True{}), Off{}}",
    ),
    "real_unet_built_as_complex": (
        "real_unet_builds_only_its_vocabulary",
        "            case False{}:\n              RealSeam{}",
        "            case False{}:\n              ComplexSeam{}",
    ),
    # The shape of spatial, registered at up only.
    "up_only_admitted": (
        "half_registered_refused",
        "        case True{}:\n          Cannot{HalfRegistered{}}",
        "        case True{}:\n          At{module(k, builds), Off{}}",
    ),
    "down_only_admitted": (
        "half_registered_refused",
        "        case False{}:\n          Cannot{HalfRegistered{}}",
        "        case False{}:\n          At{module(k, builds), Off{}}",
    ),
    "default_is_an_attention": (
        "default_only_when_undeclared",
        "    case Absent{}:\n      planned(Default{}, none_name(),",
        "    case Absent{}:\n      planned(Default{}, Name{Plain{}, True{}, True{}, True{}, "
        "False{}, True{}},",
    ),
    "declared_none_recorded_as_default": (
        "default_only_when_undeclared",
        "      planned(Declared{}, n,",
        "      planned(Default{}, n,",
    ),
    "narrow_builds_bridge": (
        "bridge_built_iff_attention_and_multicoil",
        "Plan{s, bl, bo, Narrow{}}",
        "Plan{s, bl, bo, Built{}}",
    ),
    "none_builds_bridge": (
        "bridge_built_iff_attention_and_multicoil",
        "    case Wide{}:\n      match k:\n        case IsNone{}:\n"
        "          Plan{s, bl, bo, NamesNone{}}",
        "    case Wide{}:\n      match k:\n        case IsNone{}:\n"
        "          Plan{s, bl, bo, Built{}}",
    ),
    "bridge_without_fourier_bridge": (
        "bridge_built_iff_attention_and_multicoil",
        "        case Plain{}:\n          Plan{s, bl, bo, NoFourierBridge{}}",
        "        case Plain{}:\n          Plan{s, bl, bo, Built{}}",
    ),
    "wide_attention_skips_bridge": (
        "bridge_built_iff_attention_and_multicoil",
        "        case Plain{}:\n          Plan{s, bl, bo, Built{}}",
        "        case Plain{}:\n          Plan{s, bl, bo, Narrow{}}",
    ),
    "bridge_only_builds_a_block": (
        "bridge_only_builds_no_block",
        "    case BridgeOnly{}:\n      built(builds)",
        "    case BridgeOnly{}:\n      On{}",
    ),
    "bridge_only_skips_bridge": (
        "bridge_only_builds_no_block",
        "        case BridgeOnly{}:\n          Plan{s, bl, bo, Built{}}",
        "        case BridgeOnly{}:\n          Plan{s, bl, bo, NamesNone{}}",
    ),
    # The owner's RECORD decision, both ways round.
    "narrow_bridge_only_recorded": (
        "bridge_only_without_bridge_refused",
        "Refused{BridgeNeedsCoils{}}",
        "Plan{s, bl, bo, Narrow{}}",
    ),
    "narrow_attention_refused": (
        "bridge_only_without_bridge_refused",
        "Plan{s, bl, bo, Narrow{}}",
        "Refused{BridgeNeedsCoils{}}",
    ),
    # Owner decisions of 2026-11-22: bridge_only needs a Fourier bridge, and builds
    # it on a backbone with no block seam.
    "bridge_only_outside_admitted": (
        "bridge_only_without_bridge_refused",
        "Refused{BridgeAbsent{}}",
        "Plan{s, bl, bo, NoFourierBridge{}}",
    ),
    "pure_unet_has_a_bridge": (
        "bridge_only_without_bridge_refused",
        "        case True{}:\n          Outside{}",
        "        case True{}:\n          wd",
    ),
    "seamless_bridge_only_refused": (
        "seamless_backbone_refuses_attention",
        "        case BridgeOnly{}:\n          At{Off{}, Off{}}",
        "        case BridgeOnly{}:\n          Cannot{NoAttentionSeam{}}",
    ),
}
