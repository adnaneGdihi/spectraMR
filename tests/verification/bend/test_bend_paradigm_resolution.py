"""``paradigm_of`` / ``declared_strategy_key`` / ``strategy_keys`` match the proven model.

The real functions run on seeded arms. The test recomputes, independently, the facts
the model takes as input: the strategy-table key each name spells exactly, which class
it loads (a dotted path to something that is no strategy class loads nothing), and
which paradigm each class declares. One plugin points at a class that declares no
paradigm, so "no default paradigm" is exercised on the live code.
"""

from __future__ import annotations

import importlib
import random
import sys
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training import strategy_factory as sf
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.models.capabilities import StrategyCapabilities

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "paradigm_resolution" / "model.bend"
TABLE = sf.TrainingStrategyFactory.STRATEGY_CLASS_PATHS
N_CASES = 300
NONE = 4294967295


class _Undeclared(BaseTrainingStrategy):
    capabilities = StrategyCapabilities()


PLUGINS = {"undeclared_plugin": f"{__name__}._Undeclared"}

# A table key whose class does not import (an optional dependency missing): the key is
# spelled, but no class resolves, so the arm declares no key and no paradigm.
BROKEN_KEY, BROKEN_PATH = "broken_table_key", "missing.module.BrokenStrategy"
KEYS = sorted(TABLE)

Arm = tuple[str | None, str | None]


def _load(path: str) -> type | None:
    module, _, name = path.rpartition(".")
    try:
        obj = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError):
        return None
    return obj if isinstance(obj, type) and issubclass(obj, BaseTrainingStrategy) else None


# Importable, but no training strategy: a module and a plain class.
NOT_STRATEGIES = ["os.path", "collections.OrderedDict"]


def _cases(seed: int = 0) -> list[Arm]:
    rng = random.Random(seed)
    keys = rng.sample(KEYS, 15)
    # Half the dotted paths are the classes of drawn keys, so a dotted strategy_class
    # beside a training_mode that names the same class is drawn often.
    paths = [TABLE[k] for k in keys[:4]] + rng.sample(sorted({TABLE[k] for k in KEYS}), 4)
    sc_pool = [
        None,
        "",
        *keys,
        keys[0].upper(),
        *paths,
        *NOT_STRATEGIES,
        "ext.mod.Missing",
        "nodots",
        "undeclared_plugin",
    ]
    tm_pool = [None, "", *keys, keys[1].upper(), "not_a_mode"]
    drawn = [(rng.choice(sc_pool), rng.choice(tm_pool)) for _ in range(N_CASES)]
    return [*drawn, (BROKEN_KEY, None), (None, BROKEN_KEY), (BROKEN_KEY, ""), ("", BROKEN_KEY)]


def _facts(arm: Arm) -> dict[str, object]:
    """What the model is told, recomputed without the functions under test."""
    sc, tm = arm

    def decl(name: str | None) -> str | None:
        return name if isinstance(name, str) and name in TABLE else None

    if sc in TABLE:
        sc_cls = TABLE[sc] if _load(TABLE[sc]) is not None else None
    elif sc in PLUGINS:
        sc_cls = PLUGINS[sc]
    elif sc and "." in sc and _load(sc) is not None:
        sc_cls = sc
    else:
        sc_cls = None
    return {
        "sc_set": bool(sc),
        "sc_decl": decl(sc),
        "sc_cls": sc_cls,
        "tm_set": bool(tm),
        "tm_decl": decl(tm),
        "tm_cls": TABLE[tm] if tm in TABLE and _load(TABLE[tm]) is not None else None,
    }


def _declarations() -> dict[str, str | None]:
    out = {}
    for path in [*set(TABLE.values()), *PLUGINS.values()]:
        cls = _load(path)
        out[path] = cls.resolve_paradigm(None) if cls is not None else None
    return out


def _view(arm: Arm) -> SimpleNamespace:
    return SimpleNamespace(training=SimpleNamespace(strategy_class=arm[0], training_mode=arm[1]))


# paradigm_of must RAISE when there is no paradigm; returning nothing is a silent
# fallback. The model's None means "raised", so a quiet None is reported as this.
RETURNED_NOTHING = "<paradigm_of returned no paradigm instead of raising>"


def _python_side(arm: Arm, paradigm_of=sf.paradigm_of) -> tuple[str | None, str | None]:
    try:
        paradigm = paradigm_of(_view(arm)) or RETURNED_NOTHING
    except ConfigurationError:
        paradigm = None
    declared = sf.declared_strategy_key(_view(arm)) or None
    if paradigm_of is sf.paradigm_of:
        assert sf.strategy_keys(_view(arm)) == {k for k in (paradigm, declared) if k}
    return paradigm, declared


def _bend_program(cases: list[Arm], decls: dict[str, str | None]) -> tuple[str, dict[str, int]]:
    ids: dict[str, int] = {}

    def i(name: str) -> int:
        return ids.setdefault(name, len(ids))

    def maybe(name: str | None) -> str:
        return "None{}" if name is None else f"Some{{{i(name)}}}"

    b = bend_bool
    ds = ", ".join(f"M.Decl{{{i(path)}, {maybe(par)}}}" for path, par in decls.items())
    calls = []
    for arm in cases:
        f = _facts(arm)
        calls.append(
            f"out(M.keys({b(f['sc_set'])}, {maybe(f['sc_decl'])}, {maybe(f['sc_cls'])}, "
            f"{b(f['tm_set'])}, {maybe(f['tm_decl'])}, {maybe(f['tm_cls'])}, ds()))"
        )
    defs = (
        f"def ds() -> +List<M.Decl>:\n  [{ds}]\n\n"
        "def flat(m: +Maybe<U32>) -> U32:\n"
        f"  match m:\n    case None{{}}:\n      {NONE}\n    case Some{{+x}}:\n      x\n\n"
        "def out(k: M.Keys) -> List<U32>:\n"
        "  match k:\n    case M.Keys{+p, +d}:\n      [flat(p), flat(d)]\n"
    )
    return cases_program(calls, defs=defs, returns="List<List<U32>>"), ids


@pytest.fixture(scope="module")
def plugins():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sf, "_load_plugin_strategy_paths", lambda: PLUGINS)
        mp.setitem(TABLE, BROKEN_KEY, BROKEN_PATH)
        yield


@pytest.fixture(scope="module")
def bend_side(plugins, bend_cases) -> list[tuple[str | None, str | None]]:
    text, ids = _bend_program(_cases(), _declarations())
    raw = bend_cases("paradigm_resolution", text, model=MODEL)
    names = {v: k for k, v in ids.items()}
    return [tuple(None if x == NONE else names[x] for x in row) for row in raw]


def test_python_matches_the_proven_model(plugins, bend_side) -> None:
    assert_agrees(_cases(), _python_side, bend_side, show=3)


def test_cases_cover_every_route(bend_side) -> None:
    cases = _cases()
    rows = list(zip(cases, bend_side, strict=True))
    assert any(a[0] == "undeclared_plugin" and par is None for a, (par, _) in rows), (
        "undeclared class"
    )
    assert any(not a[0] and a[1] in TABLE and par for a, (par, _) in rows), (
        "paradigm via training_mode"
    )
    assert any(a[0] and a[1] in TABLE and par is None for a, (par, _) in rows), (
        "no fallback to the mode"
    )
    assert any(decl and decl == a[0] for a, (_, decl) in rows), "declared key from strategy_class"
    assert any(decl and decl == a[1] for a, (_, decl) in rows), "declared key from training_mode"
    assert any(par is None and decl is None for _, (par, decl) in rows), "nothing named"
    assert any(a[0] and "." in a[0] and decl == a[1] and par for a, (par, decl) in rows), (
        "dotted strategy_class beside an agreeing training_mode"
    )
    assert any(
        a[0] and "." in a[0] and a[1] in TABLE and par is None and decl is None
        for a, (par, decl) in rows
    ), "dotted strategy_class beside a conflicting training_mode"
    assert any(a[0] and a[0] != a[0].lower() and decl is None for a, (_, decl) in rows), (
        "a case-folded key is no key"
    )
    assert any(a[0] in NOT_STRATEGIES for a, _ in rows), "a dotted path that is no strategy"
    broken = [(a, row) for a, row in rows if BROKEN_KEY in a]
    assert {a for a, _ in broken} >= {(BROKEN_KEY, None), (None, BROKEN_KEY)}, "broken key"
    assert all(row == (None, None) for _, row in broken), "a key whose class does not import"


def _mode_fallback(arm: Arm) -> tuple[str | None, str | None]:
    paradigm, declared = _python_side(arm)
    cls = _load(TABLE[arm[1]]) if arm[1] in TABLE else None
    if paradigm is None and cls is not None:
        paradigm = cls.resolve_paradigm(None)
    return paradigm, declared


def _mode_key_first(arm: Arm) -> tuple[str | None, str | None]:
    paradigm, declared = _python_side(arm)
    tm = arm[1].lower() if isinstance(arm[1], str) and arm[1].lower() in TABLE else None
    return paradigm, tm or declared


def _case_folded_key(arm: Arm) -> tuple[str | None, str | None]:
    paradigm, declared = _python_side(arm)
    folded = [n.lower() for n in arm if isinstance(n, str) and n.lower() in TABLE]
    return paradigm, declared or (folded[0] if folded else None)


def _key_without_class(arm: Arm) -> tuple[str | None, str | None]:
    paradigm, declared = _python_side(arm)
    named = [n for n in arm if isinstance(n, str) and n in TABLE]
    return paradigm, declared or (named[0] if named else None)


def _quiet_none(config):
    try:
        return sf.paradigm_of(config)
    except ConfigurationError:
        return None


def _returns_nothing_instead_of_raising(arm: Arm) -> tuple[str | None, str | None]:
    return _python_side(arm, paradigm_of=_quiet_none)


@pytest.mark.parametrize(
    "mutant",
    [
        _mode_fallback,
        _mode_key_first,
        _returns_nothing_instead_of_raising,
        _case_folded_key,
        _key_without_class,
    ],
)
def test_planted_python_mutation_is_caught(mutant, plugins, bend_side) -> None:
    assert [mutant(a) for a in _cases()] != bend_side


def test_module_is_importable_by_the_plugin_path() -> None:
    assert sys.modules[__name__]._Undeclared is _Undeclared
