"""Weight-decay exclusion matches the proven model: classification, refusal and group split.

Small torch modules carry the shapes the rule names: torch norm layers, biases,
position tables (``pos_embed``, ``relative_position_bias_table``, ``mask_token``, an
upper-case ``Pos_Embed``), lookalikes (``posterior``, ``biases``, ``unbiased``,
``normal_scale``), a 1-D content parameter, a scalar gate, a frozen parameter, class-
declared categories, a parameter shared between a norm layer and a plain module, one
shared between a plain module and a class-declared one (classified on its second visit),
and an invalid class category. Each (module, parameter) visit goes to the model in
``model.modules()`` order with the production ``_tokens``, ``_NORM_TYPES`` and
``attention_gammas``; ``classify_parameters`` and the refusal of
``apply_weight_decay_exclusion`` run on all 16 category subsets. The group split is in
``test_bend_param_groups_split.py``.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch
from bend_toolchain import BEND_ROOT, assert_covers, bend_bool, cases_program, plant
from torch import nn

import spectramr.infrastructure.training.weight_decay_exclusion as wde
from spectramr.models.generators.attention_gamma_groups import attention_gammas

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "param_groups" / "model.bend"
CATS = wde.WEIGHT_DECAY_EXCLUDE_CATEGORIES
SUBSETS = [c for r in range(len(CATS) + 1) for c in itertools.combinations(CATS, r)]
LABELS = {"gamma": "LGamma", "position": "LPosition", "bias": "LBias"}
LABELS |= {"norm_layer": "LNormLayer", "one_dim": "LOneDim"}


class Plain(nn.Module):
    def __init__(self, **shapes) -> None:
        super().__init__()
        for name, shape in shapes.items():
            self.register_parameter(name, nn.Parameter(torch.zeros(*shape)))


class PositionTable(Plain):
    weight_decay_category = "position"


class NormClaim(Plain):
    weight_decay_category = "norm"


class Misdeclared(Plain):
    weight_decay_category = "normal"


def _model() -> nn.Module:
    m = nn.Module()
    m.ln = nn.LayerNorm(4)
    m.lin = nn.Linear(4, 4)
    m.plain = Plain(
        pos_embed=(2, 4), relative_position_bias_table=(3, 2), Pos_Embed=(2, 2),
        mask_token=(1, 1, 4), posterior=(2, 2), biases=(2, 2), unbiased=(2, 2),
        normal_scale=(2, 2), D=(4,), gate=(1,), pos_frozen=(2, 2),
    )  # fmt: skip
    m.plain.pos_frozen.requires_grad_(False)
    m.table = PositionTable(table=(3, 3))
    m.plain.shared_norm = m.ln.weight  # first visit: the norm layer
    m.lead = Plain(claimed=(2, 2))
    m.claim = NormClaim()
    m.claim.claimed = m.lead.claimed  # classified only by the class on its second visit
    return m


def _bad_model() -> nn.Module:
    m = nn.Module()
    m.plain = Plain(weight=(2, 2), bias=(2,))
    m.bad = Misdeclared(table=(2, 2))
    return m


def _chars(s: str) -> str:
    return "[" + ", ".join(str(ord(c)) for c in s) + "]"


def _decl(module: nn.Module) -> str:
    declared = getattr(type(module), "weight_decay_category", None)
    if declared is None:
        return "M.Undeclared{}"
    return f"M.Declares{{M.{declared.capitalize()}{{}}}}" if declared in CATS else "M.Invalid{}"


def _visits(model: nn.Module, cats: tuple[str, ...], pid: dict[int, int]) -> str:
    gammas = {id(p) for p in attention_gammas(model)}
    flags = ", ".join(bend_bool(c in cats) for c in CATS)
    tagged = []
    for module in model.modules():
        for leaf, p in module.named_parameters(recurse=False):
            toks = "[" + ", ".join(_chars(t) for t in sorted(wde._tokens(leaf))) + "]"
            facts = [p.requires_grad, id(p) in gammas, p.numel() == 1]
            isn, nd1 = isinstance(module, wde._NORM_TYPES), p.ndim == 1
            call = (
                f"M.visit({', '.join(bend_bool(f) for f in facts)}, {toks}, {_chars(leaf)}, "
                f"{bend_bool(isn)}, {bend_bool(nd1)}, {_decl(module)}, {flags})"
            )
            tagged.append(f"M.Tagged{{{pid[id(p)]}n, {call}}}")
    return "M.collect([" + ", ".join(tagged) + "], [])"


def _pids(model: nn.Module) -> dict[int, int]:
    """Each distinct parameter numbered in visit order."""
    pid: dict[int, int] = {}
    for module in model.modules():
        for _, p in module.named_parameters(recurse=False):
            pid.setdefault(id(p), len(pid))
    return pid


MODELS = {"main": _model(), "misdeclared": _bad_model()}
PIDS = {name: _pids(m) for name, m in MODELS.items()}
CLASSIFY = [(name, cats) for name in MODELS for cats in SUBSETS]

_OUT = """def lab(l: M.Label) -> U32:
  match l:
    case M.LGamma{}:
      1
    case M.LPosition{}:
      2
    case M.LBias{}:
      3
    case M.LNormLayer{}:
      4
    case M.LOneDim{}:
      5
    case M.Unclassified{}:
      6
    case M.Refused{}:
      7

def tags(ts: +List<M.Tagged>) -> List<List<U32>>:
  match ts:
    case Nil{}:
      []
    case Con{h, t}:
      match h:
        case M.Tagged{p, l}:
          Con{[U32.from_nat(p), lab(l)], tags(t)}

def out(o: M.Out) -> List<List<U32>>:
  match o:
    case M.Raised{}:
      [[99]]
    case M.Entries{es}:
      tags(es)

def applied(v: M.Verdict) -> List<List<U32>>:
  match v:
    case M.Applied{}:
      [[1]]
    case M.Rejected{}:
      [[0]]
"""
_CODE = dict(enumerate(["", *LABELS.values(), "Unclassified", "Refused"]))


@pytest.fixture(scope="module")
def bend_classes(bend_cases) -> list:
    calls = []
    for name, cats in CLASSIFY:
        v = _visits(MODELS[name], cats, PIDS[name])
        calls += [f"out({v})", f"applied(M.verdict({v}))"]
    rows = bend_cases(
        "param_classes",
        cases_program(calls, defs=_OUT, returns="List<List<List<U32>>>"),
        model=MODEL,
    )
    return [
        ("raised" if o == [[99]] else [(p, _CODE[lab]) for p, lab in o], v == [[1]])
        for o, v in zip(rows[::2], rows[1::2], strict=True)
    ]  # fmt: skip


def _py_classes(case, mod=wde) -> tuple:
    name, cats = case
    model, pid = MODELS[name], PIDS[name]
    try:
        found = mod.classify_parameters(model, cats)
    except ValueError:
        out = "raised"
    else:
        out = [(pid[k], LABELS[v]) for k, v in found.items()]
    try:
        mod.apply_weight_decay_exclusion(list(model.parameters()), model, cats, 0.01)
    except ValueError:
        return out, False
    return out, True


def test_classification_matches_the_proven_model(bend_classes) -> None:
    bad = [
        (c, p, b) for c, b in zip(CLASSIFY, bend_classes, strict=True) if (p := _py_classes(c)) != b
    ]
    assert not bad, (len(bad), bad[:3])


def test_classification_covers_every_route(bend_classes) -> None:
    labels = {lab for out, _ in bend_classes if out != "raised" for _, lab in out}
    assert_covers(labels, set(LABELS.values()), "label")
    assert_covers({out == "raised" for out, _ in bend_classes}, {True, False}, "refusal")
    assert_covers({ok for _, ok in bend_classes}, {True, False}, "verdict")


def _mutant(old: str, new: str) -> SimpleNamespace:
    """The module's two entry points recompiled with ``old`` replaced once."""
    names = ("classify_parameters", "apply_weight_decay_exclusion")
    return SimpleNamespace(**{n: plant(wde, old, new, n) for n in names})


_MUTANTS = {
    "token_prefix": (
        '"position": bool(tokens & {"pos", "position"})',
        '"position": any(t.startswith("pos") for t in tokens)',
    ),
    "mask_token_ignored": (' or leaf == "mask_token"', ""),
    "bias_substring": ('"bias": "bias" in tokens,', '"bias": "bias" in leaf.lower(),'),
    "gamma_scalar_ignored": ("in gamma_ids or param.numel() == 1", "in gamma_ids"),
    "precedence_reversed": ("for c in order if fits[c]", "for c in reversed(order) if fits[c]"),
    "name_makes_norm": (
        '"norm": is_norm or (param.ndim == 1 and "bias" not in tokens),',
        '"norm": is_norm or (param.ndim == 1 and "bias" not in tokens) or "norm" in leaf,',
    ),
    "undeclared_assigned": (
        "order = [c for c in WEIGHT_DECAY_EXCLUDE_CATEGORIES if c in set(categories)]",
        "order = list(WEIGHT_DECAY_EXCLUDE_CATEGORIES)",
    ),
    "norm_labels_swapped": (
        'hit = "norm_layer" if is_norm else "one_dim"',
        'hit = "one_dim" if is_norm else "norm_layer"',
    ),
    "class_category_ignored": ("fits[declared] = True", "pass"),
    "invalid_category_ignored": (
        "if declared is not None and declared not in WEIGHT_DECAY_EXCLUDE_CATEGORIES:",
        "if False:",
    ),
    "frozen_classified": (
        "if not param.requires_grad or id(param) in found:",
        "if id(param) in found:",
    ),
    "shared_relabelled": (
        "if not param.requires_grad or id(param) in found:",
        "if not param.requires_grad:",
    ),
    "unclassified_recorded": (
        "            if hit is not None:\n                found[id(param)] = hit",
        "            found[id(param)] = hit",
    ),
    "nothing_matched_applied": ("    if not category_of:\n", "    if False:\n"),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_classification_mutation_is_caught(name, bend_classes) -> None:
    mod = _mutant(*_MUTANTS[name])

    def run(case):
        try:
            return _py_classes(case, mod)
        except KeyError:  # a label the record does not know is a disagreement too
            return None

    assert any(run(c) != b for c, b in zip(CLASSIFY, bend_classes, strict=True))
