"""Which attention a k-space backbone builds is decided as the proven Bend model decides it.

One law set (``verification/bend/construct/attention_selection``) proves ``attention_plan``.
Here the same facts go through it on a finite space drawn from the live attention and
backbone registries (every registered name, two planted registrations, one unregistered
name and the absent declaration, at every backbone, flag and width), and on every
loadable experiments/inprogress k-space cold-diffusion arm through ``plan_facts.attention``.
The seam each backbone should have and the bridge width class are stated by the model and
the intent's renderer, never read from ``ATTENTION_SEAM`` or ``BRIDGE_MIN_OUT_CHANNELS``.
"""

from __future__ import annotations

import functools
import itertools
import re
from dataclasses import replace
from typing import Any

import attention_selection_mutants as mutants
import pytest
from bend_toolchain import BEND_ROOT, REPO, cases_program

from spectramr.infrastructure.validation.plan_facts.attention import (
    AttentionFact,
    attention_inputs,
    name_facts,
)
from spectramr.infrastructure.validation.plan_facts.intents.declared_attention_is_built import (
    decide_call,
)
from spectramr.models.blocks import attention_plan as ap
from spectramr.models.blocks import kspace_attention_registry as reg
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "construct" / "attention_selection"
_SRC, _SITE = ("Default", "Declared"), ("Off", "On")
_BR = ("NoFourierBridge", "NamesNone", "Built", "Narrow")
_WHY = (
    "Unknown",
    "NoAttentionSeam",
    "NotRealVocabulary",
    "HalfRegistered",
    "BridgeNeedsCoils",
    "BridgeAbsent",
)
#: Planted registrations: the part-of-the-pair and all-three position shapes no live name has.
PLANTED = {"_c8_down_only": frozenset({"down"}), "_c8_everywhere": reg.POSITIONS}
UNREGISTERED = ("no_such_attention", "SELF")
FLAGS = (None, False, True)
WIDTHS = (None, 1, 2, 3, 4, 8)
IN = "experiments/inprogress"
ARMS = {
    "c0": f"{IN}/kspace_filling/relaunch_c0/experiment_11_c0.yaml",
    "coil_agnostic": f"{IN}/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
    "bridge_only": f"{IN}/kspace_filling/relaunch_c0/experiment_11_c0_attn_bridge_only.yaml",
    "knee_attention": f"{IN}/kspace_filling_fastmri_knee/"
    "fastmri_knee_experiment_11_kspace_cold_diffusion.yaml",
    "diffusion_4060": f"{IN}/diffusion/experiment_11_fourier_bridge.yaml",
    "default": f"{IN}/conformal/exp_pathology_recall_certificate.yaml",
    "bottleneck": f"{IN}/kspace_filling/experiment_130_ti_ccd.yaml",
}


def _plan_code(s: int, bl: int, bo: int, br: int) -> int:
    return 100 + 16 * s + 8 * bl + 4 * bo + br


def _out_def() -> str:
    lines = ["def out(o: AS.Out) -> U32:", "  match o:", "    case AS.Plan{+s, +bl, +bo, +b}:"]
    lines.append("      match s:")
    for i, s in enumerate(_SRC):
        lines += [f"        case AS.{s}{{}}:", "          match bl:"]
        for j, bl in enumerate(_SITE):
            lines += [f"            case AS.{bl}{{}}:", "              match bo:"]
            for k, bo in enumerate(_SITE):
                lines += [f"                case AS.{bo}{{}}:", "                  match b:"]
                for m, br in enumerate(_BR):
                    lines += [f"                    case AS.{br}{{}}:", f"                      {_plan_code(i, j, k, m)}"]  # fmt: skip
    lines += ["    case AS.Refused{+w}:", "      match w:"]
    for n, w in enumerate(_WHY):
        lines += [f"        case AS.{w}{{}}:", f"          {n}"]
    return "\n".join(lines) + "\n"


_REASONS = (
    ("is unknown", 0),
    ("has no attention seam", 1),
    ("real unet seam", 2),
    ("is registered only at", 3),
    ("has no Fourier bridge", 5),
    ("builds only the bridge attention", 4),
)


def _bridge(p: Any) -> int:
    if not p.bridge and p.bridge_reason == "no Fourier bridge":
        return 0
    if not p.bridge and p.bridge_reason == "attention_type is none":
        return 1
    if p.bridge and p.bridge_reason == "built":
        return 2
    return 3 if not p.bridge and p.bridge_reason.startswith("out_channels=") else -3


def python_code(args: dict[str, Any]) -> int:
    """``attention_plan``'s answer, read from the module so a monkeypatched mutant is what runs."""
    try:
        p = ap.attention_plan(**args)
    except Exception:  # a crashing mutant disagrees
        return -1
    if isinstance(p, ap.AttentionRefusal):
        return next((code for text, code in _REASONS if text in p.reason), -4)
    name = "none" if args["declared"] is None else args["declared"]
    if p.attention != name or p.block not in ("none", name) or p.bottleneck not in ("none", name):
        return -2  # a substituted name never matches the model
    src = {"default": 0, "declared": 1}.get(p.source, -9)
    return _plan_code(src, p.block != "none", p.bottleneck != "none", _bridge(p))


@pytest.fixture(scope="module", autouse=True)
def _planted():
    def _identity(site, kw):
        return None

    for name, positions in PLANTED.items():
        reg._REGISTRY[name] = reg.KSpaceAttentionEntry(
            name, _identity, frozenset(), positions, reg.FEATURE_DOMAINS
        )
    yield
    for name in PLANTED:
        reg._REGISTRY.pop(name, None)


def _backbones() -> list[str]:
    from spectramr.models.generators.backbone_builders import registered_backbone_names

    return sorted({*registered_backbone_names(), "no_such_backbone"})


@pytest.fixture(scope="module")
def finite(_planted) -> list[dict[str, Any]]:
    names = [None, *sorted(reg.registered_kspace_attention()), *UNREGISTERED]
    grid = itertools.product(_backbones(), names, FLAGS, FLAGS, WIDTHS)
    return [
        {
            "backbone_type": b,
            "declared": n,
            "force_pure_kspace": p,
            "use_complex_conv": c,
            "out_channels": w,
        }
        for b, n, p, c, w in grid
    ]


@functools.cache
def _live_inputs() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every loadable inprogress k-space cold-diffusion arm's arguments, loaded once per process."""
    from spectramr.config.settings import TrainingSettings

    pat = re.compile(r"^\s*model_type:\s*kspace_cold_diffusion\b", re.M)
    rows = []
    for path in tracked_yamls(REPO / IN):
        if "archive" in path.parts or not pat.search(path.read_text(errors="ignore")):
            continue
        try:
            args = attention_inputs(TrainingSettings.from_yaml(path))
        except Exception:  # an unloadable arm decides nothing; the load gate owns it
            continue
        if args is not None:
            rows.append((str(path.relative_to(REPO)), args))
    return tuple(rows)


@pytest.fixture(scope="module")
def live() -> tuple[tuple[str, dict[str, Any]], ...]:
    return _live_inputs()


def _fact(args: dict[str, Any]) -> AttentionFact:
    return AttentionFact(**args, name=name_facts(args["declared"]))


@pytest.fixture(scope="module")
def bend_side(finite, live, bend_cases) -> dict[str, int]:
    calls = sorted({decide_call(_fact(a)) for a in [*finite, *(a for _, a in live)]})
    text = cases_program(
        (f"out({c})" for c in calls), defs=_out_def(), imports=("./model.bend as AS",)
    )
    codes = bend_cases("attention_selection", text, model=LAW_DIR / "model.bend")
    return dict(zip(calls, codes, strict=True))


def _disagreements(cases, bend_side) -> list[tuple[dict, int, int]]:
    out = []
    for a in cases:
        p, b = python_code(a), bend_side[decide_call(_fact(a))]
        if p != b:
            out.append((a, p, b))
    return out


def test_python_matches_the_proven_model(finite, live, bend_side) -> None:
    bad = _disagreements([*finite, *(a for _, a in live)], bend_side)
    assert not bad, bad[:5]


def test_cases_cover_every_route_with_both_outcomes(finite, live, bend_side) -> None:
    codes = {bend_side[decide_call(_fact(a))] for a in finite}
    assert set(range(len(_WHY))) <= codes, "a refusal route is never taken"
    sites = {(c - 100) // 4 for c in codes if c >= 100}
    bridges = {(c - 100) % 4 for c in codes if c >= 100}
    # none by default; declared: none, a block module, a bottleneck module.
    assert sites == {0, 4, 6, 5}
    assert bridges == set(range(len(_BR)))
    assert len(finite) > 10_000 and len(live) >= 400, (len(finite), len(live))


@pytest.mark.parametrize(
    ("backbone", "pure", "out", "code"),
    [
        ("dit", False, 8, _plan_code(1, 0, 0, 2)),  # no block seam, bridge built
        ("dit", False, 2, 4),  # narrow
        ("dit", False, None, 5),  # outside a bridge
        ("unet", True, 8, 5),  # PureKSpaceUNet: no Fourier bridge
        ("complex_unet", True, None, 5),  # a bare ComplexUNet
    ],
    ids=["seamless_bridge", "seamless_narrow", "seamless_outside", "pure_unet", "bare"],
)
def test_bridge_only_needs_a_fourier_bridge_not_a_seam(
    backbone, pure, out, code, bend_side
) -> None:
    args = {
        "backbone_type": backbone,
        "declared": "bridge_only",
        "force_pure_kspace": pure,
        "use_complex_conv": False,
        "out_channels": out,
    }
    assert python_code(args) == bend_side[decide_call(_fact(args))] == code


def test_the_named_arms_plan_as_the_ruling_says(live, bend_side) -> None:
    by_arm = dict(live)
    for key, arm in ARMS.items():
        assert arm in by_arm, f"named arm {key} did not load: {arm}"
    code = {k: bend_side[decide_call(_fact(by_arm[a]))] for k, a in ARMS.items()}
    assert code["c0"] == code["coil_agnostic"] == code["diffusion_4060"] == _plan_code(1, 0, 0, 1)
    assert code["bridge_only"] == _plan_code(1, 0, 0, 2)
    assert code["knee_attention"] == _plan_code(1, 1, 0, 3)  # bridge recorded, not built
    assert code["default"] == _plan_code(0, 0, 0, 1)
    assert code["bottleneck"] == _plan_code(1, 0, 1, 2)


def test_the_live_registry_facts_the_laws_take_as_given() -> None:
    """The registrations the laws state as hypotheses (bridge_only, none, spatial, CC-OLMPA)."""
    facts = {n: name_facts(n) for n in ("none", "bridge_only", "spatial", "cross_contrast_olmpa")}
    assert facts["none"] == replace(facts["none"], real=True, builds_block=False)
    assert facts["none"].positions == {"down", "up"}
    assert not facts["bridge_only"].builds_block and not facts["bridge_only"].real
    assert facts["spatial"].positions == {"up"}
    assert facts["cross_contrast_olmpa"].positions == {"bottleneck"}


def test_a_pure_unet_refusal_names_pure_kspace_unet() -> None:
    kw = {"use_complex_conv": False, "out_channels": 8}
    pure = ap.attention_plan("unet", "self", force_pure_kspace=True, **kw)
    other = ap.attention_plan("dit", "self", force_pure_kspace=True, **kw)
    assert "PureKSpaceUNet" in pure.reason and "PureKSpaceUNet" not in other.reason


@pytest.mark.parametrize("name", sorted(mutants.MUTANTS))
def test_planted_python_mutation_is_caught(name, finite, bend_side, monkeypatch) -> None:
    attr, make = mutants.MUTANTS[name]
    monkeypatch.setattr(ap, attr, make())
    assert _disagreements(finite, bend_side), name
