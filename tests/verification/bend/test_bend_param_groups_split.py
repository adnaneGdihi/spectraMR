"""``apply_weight_decay_exclusion``'s group split matches the proven model.

The module of ``test_bend_param_groups.py`` is split over all 15 non-empty category
subsets at two default decays, as a flat parameter list and as keyed groups: two that
share the parameters, one already at weight_decay 0, one with nothing excluded (always
whole), one whose parameters may all be excluded (sibling only). Each parameter's
excluded flag is the production ``classify_parameters``. An output group is read as
its keys other than ``params`` and ``weight_decay``, whether its weight_decay is the
source group's or set to 0, and its parameters.
"""

from __future__ import annotations

import pytest
from bend_toolchain import BEND_ROOT, assert_covers, bend_bool, cases_program, plant
from test_bend_param_groups import MODELS, PIDS, SUBSETS
from torch import nn

import spectramr.infrastructure.training.weight_decay_exclusion as wde

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "param_groups" / "model.bend"
MISSING = object()
KEYS = ["betas", "lr", "name"]


def _groups(model: nn.Module) -> dict[str, list]:
    ps, m = list(model.parameters()), model
    return {
        "flat": ps,
        "keyed": [
            {"params": ps[: len(ps) // 2], "lr": 1e-3, "name": "a"},
            {"params": ps[len(ps) // 2 :], "betas": (0.9, 0.99), "name": "b"},
            {"params": [m.ln.weight, m.plain.D], "weight_decay": 0.0, "name": "c"},
            {"params": [m.lin.weight, m.plain.posterior], "weight_decay": 0.05, "name": "d"},
            {"params": [m.plain.D, m.plain.gate], "lr": 1e-4, "name": "e"},
        ],
    }


SPLITS = [(g, cats, wd) for g in ("flat", "keyed") for cats in SUBSETS[1:] for wd in (0.01, 0.0)]


def _source(out: dict, groups: list) -> dict:
    return next((g for g in groups if g.get("name", MISSING) == out.get("name", MISSING)), {})


def _shape(groups: list, out: list[dict], pid: dict[int, int]) -> list:
    rows = []
    for o in out:
        src = _source(o, groups) if isinstance(groups[0], dict) else {}
        same = o.get("weight_decay", MISSING) == src.get("weight_decay", MISSING)
        wd = "Kept" if same else "Zeroed" if o.get("weight_decay") == 0.0 else "Other"
        keys = sorted(set(o) - {"params", "weight_decay"})
        rows.append((keys, wd, [pid[id(p)] for p in o["params"]]))
    return rows


def _py_split(case, apply=wde.apply_weight_decay_exclusion) -> list:
    g, cats, wd = case
    model = MODELS["main"]
    groups = _groups(model)[g]
    try:
        return _shape(groups, apply(groups, model, cats, wd), PIDS["main"])
    except ValueError:
        return ["raised"]


def _bend_split(case) -> list[str]:
    """One ``M.split`` per input group, with the production classification as ``ex``."""
    g, cats, wd = case
    model = MODELS["main"]
    groups = _groups(model)[g]
    groups = groups if isinstance(groups[0], dict) else [{"params": groups}]
    excluded = wde.classify_parameters(model, cats)
    calls = []
    for src in groups:
        wd0 = float(src.get("weight_decay", wd)) == 0.0
        keys = ", ".join(str(KEYS.index(k)) for k in sorted(set(src) - {"params", "weight_decay"}))
        ps = ", ".join(
            f"M.P{{{PIDS['main'][id(p)]}n, {bend_bool(id(p) in excluded)}}}" for p in src["params"]
        )
        calls.append(f"groups(M.split({bend_bool(wd0)}, [{keys}], [{ps}]))")
    return calls


_GROUP = """def wd(w: M.WD) -> U32:
  match w:
    case M.Kept{}:
      0
    case M.Zeroed{}:
      1

def nats(xs: +List<Nat>) -> List<U32>:
  match xs:
    case Nil{}:
      []
    case Con{h, t}:
      Con{U32.from_nat(h), nats(t)}

def copy(xs: +List<U32>) -> List<U32>:
  match xs:
    case Nil{}:
      []
    case Con{h, t}:
      Con{h, copy(t)}

def groups(gs: +List<M.Group>) -> List<List<List<U32>>>:
  match gs:
    case Nil{}:
      []
    case Con{h, t}:
      match h:
        case M.Group{k, w, ps}:
          Con{[copy(k), [wd(w)], nats(ps)], groups(t)}
"""


@pytest.fixture(scope="module")
def bend_nested(bend_cases) -> list:
    """Per case, per input group, the model's output groups."""
    program = cases_program(
        [f"[{', '.join(_bend_split(c))}]" for c in SPLITS],
        defs=_GROUP,
        returns="List<List<List<List<List<U32>>>>>",
    )
    return bend_cases("param_splits", program, model=MODEL)


@pytest.fixture(scope="module")
def bend_splits(bend_nested) -> list:
    return [
        [(sorted(KEYS[k] for k in keys), ("Kept", "Zeroed")[w], ps) for g in row for keys, (w,), ps in g]
        for row in bend_nested
    ]  # fmt: skip


def test_split_matches_the_proven_model(bend_splits) -> None:
    bad = [(c, p, b) for c, b in zip(SPLITS, bend_splits, strict=True) if (p := _py_split(c)) != b]
    assert not bad, (len(bad), bad[:2])


def test_split_cases_cover_every_route(bend_nested) -> None:
    kinds = {
        "split" if len(g) == 2 else ("whole", "sibling only")[g[0][1][0]]
        for row in bend_nested
        for g in row
    }
    assert_covers(kinds, {"whole", "split", "sibling only"}, "group split")
    assert any(float(s.get("weight_decay", 1)) == 0.0 for s in _groups(MODELS["main"])["keyed"])


_SPLIT_MUTANTS = {
    "zero_decay_split": (
        'if not leaving or float(group.get("weight_decay", default_weight_decay)) == 0.0:',
        "if not leaving:",
    ),
    "excluded_also_decayed": (
        "if rest := [p for p in members if id(p) not in taken]:",
        "if rest := list(members):",
    ),
    "empty_decayed_group_kept": (
        "        if rest := [p for p in members if id(p) not in taken]:\n",
        "        rest = [p for p in members if id(p) not in taken]\n        if True:\n",
    ),
    "sibling_keeps_decay": ('"params": leaving, "weight_decay": 0.0}', '"params": leaving}'),
    "sibling_drops_group_keys": (
        '{**group, "params": leaving, "weight_decay": 0.0}',
        '{"params": leaving, "weight_decay": 0.0}',
    ),
}


@pytest.mark.parametrize("name", sorted(_SPLIT_MUTANTS))
def test_planted_split_mutation_is_caught(name, bend_splits) -> None:
    apply = plant(wde, *_SPLIT_MUTANTS[name], "apply_weight_decay_exclusion")
    assert any(_py_split(c, apply) != b for c, b in zip(SPLITS, bend_splits, strict=True))
