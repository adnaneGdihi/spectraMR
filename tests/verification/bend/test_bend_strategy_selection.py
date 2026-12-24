"""``get_strategy_class`` selects exactly what the proven Bend ladder selects.

The real factory runs; only two things are stubbed so no strategy module is imported:
the plugin entry-point enumeration (drawn per case, some entry points unimportable) and
``importlib`` inside the factory module (a drawn set of module paths is importable, and
each path loads one stand-in class). The route the factory took is read back from the
returned class and compared with the Bend ``Pick``. Whether a training_mode names the
class strategy_class loads is recomputed here from the table, never from the factory.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training import strategy_factory as sf
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "strategy_selection" / "model.bend"
TABLE = sf.TrainingStrategyFactory.STRATEGY_CLASS_PATHS
N_CASES = 300
TAGS = ("ByTable", "ByPlugin", "ByPath")

# (strategy_class, training_mode, plugin names, importable plugin names, importable dotted names)
Case = tuple[str | None, str | None, frozenset[str], frozenset[str], frozenset[str]]

# A table entry whose class does not import: the factory refuses it, it never falls
# through to a plugin or a default.
BROKEN_KEY, BROKEN_PATH = "broken_table_key", "missing.module.BrokenStrategy"


@pytest.fixture(autouse=True, scope="module")
def _broken_table_entry():
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(TABLE, BROKEN_KEY, BROKEN_PATH)
        yield


def _pool(rng: random.Random) -> list[str]:
    keys = rng.sample(sorted(TABLE), 12)
    # Two keys that load one class, so an agreeing training_mode is drawn often.
    shared = next(k for k in sorted(TABLE) if sum(v == TABLE[k] for v in TABLE.values()) > 1)
    twins = [k for k in sorted(TABLE) if TABLE[k] == TABLE[shared]][:2]
    dotted = [f"ext.mod{i}.Strategy{i}" for i in range(6)]
    return keys + twins + dotted + ["plugin_a", "plugin_b", "nodots", "Gan", BROKEN_KEY]


def _cases(seed: int = 0) -> list[Case]:
    rng = random.Random(seed)
    pool = _pool(rng)
    out: list[Case] = []
    for _ in range(N_CASES):
        sc = rng.choice([None, "", *pool])
        # Half the arms declare no training_mode, so each strategy_class rung is reached.
        tm = rng.choice([None, ""]) if rng.random() < 0.5 else rng.choice(pool)
        plug = frozenset(n for n in pool if "." not in n and rng.random() < 0.25)
        # Sorted: a frozenset iterates in hash order, which PYTHONHASHSEED changes.
        pok = frozenset(n for n in sorted(plug) if rng.random() < 0.6)
        imp = frozenset(n for n in pool if "." in n and rng.random() < 0.5)
        out.append((sc, tm, plug, pok, imp))  # "" reaches Python as written
    return out


def _plugin_path(name: str, pok: frozenset[str]) -> str:
    return f"plugins.{name}.P" if name in pok else f"missing_plugins.{name}.P"


def _agree(case: Case) -> bool:
    """training_mode names the class strategy_class loads, by the path each one names."""
    sc, tm, plug, pok, _ = case
    if not sc or not tm or tm not in TABLE:
        return False
    target = TABLE[sc] if sc in TABLE else _plugin_path(sc, pok) if sc in plug else sc
    return target == TABLE[tm]


_CLASSES: dict[str, type] = {}


def _stand_in(path: str) -> type:
    """One class per dotted path, so class identity is path identity."""
    if path not in _CLASSES:
        _CLASSES[path] = type(path.rsplit(".", 1)[1], (BaseTrainingStrategy,), {"path": path})
    return _CLASSES[path]


class _Module:
    def __init__(self, path: str) -> None:
        self._path = path

    def __getattr__(self, name: str) -> type:
        return _stand_in(f"{self._path}.{name}")


def _python_pick(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str | None]:
    sc, tm, plug, pok, imp = case
    plugin_paths = {n: _plugin_path(n, pok) for n in plug}
    paths = [p for p in TABLE.values() if p != BROKEN_PATH]
    good_plugins = [p for p in plugin_paths.values() if not p.startswith("missing_")]
    importable = {p.rsplit(".", 1)[0] for p in [*paths, *good_plugins, *imp]}

    def import_module(path: str) -> _Module:
        if path not in importable:
            raise ImportError(path)
        return _Module(path)

    monkeypatch.setattr(sf, "_load_plugin_strategy_paths", lambda: plugin_paths)
    monkeypatch.setattr(sf, "importlib", SimpleNamespace(import_module=import_module))
    training = SimpleNamespace(strategy_class=sc, training_mode=tm)
    try:
        got = sf.TrainingStrategyFactory().get_strategy_class(SimpleNamespace(training=training))
    except ConfigurationError:
        return ("Refused", None)
    name = sc or tm
    if name in TABLE and got.path == TABLE[name]:
        return ("ByTable", name)
    if got.path == plugin_paths.get(name):
        return ("ByPlugin", name)
    return ("ByPath", name)


def _bend_program(cases: list[Case]) -> tuple[str, dict[str, int]]:
    ids: dict[str, int] = {}
    for sc, tm, plug, _, imp in cases:
        for n in [sc, tm, *sorted(plug), *sorted(imp)]:
            if n:
                ids.setdefault(n, len(ids))
    # `ok`: the table keys whose class imports. A table key outside it refuses.
    tbl = ", ".join(str(ids[k]) for k in sorted(TABLE) if k in ids)
    ok = ", ".join(str(ids[k]) for k in sorted(TABLE) if k in ids and TABLE[k] != BROKEN_PATH)

    def maybe(n: str | None) -> str:
        return "None{}" if not n else f"Some{{{ids[n]}}}"

    def lst(ns: frozenset[str]) -> str:
        return "[" + ", ".join(str(ids[n]) for n in sorted(ns)) + "]"

    calls = [
        f"out(M.select({maybe(c[0])}, {maybe(c[1])}, {bend_bool(_agree(c))}, tbl(), ok(), "
        f"{lst(c[2])}, {lst(c[3])}, {lst(c[4])}))"
        for c in cases
    ]
    arms = "".join(f"    case M.{tag}{{+n}}:\n      [{i + 1}, n]\n" for i, tag in enumerate(TAGS))
    defs = (
        f"def tbl() -> +List<U32>:\n  [{tbl}]\n\n"
        f"def ok() -> +List<U32>:\n  [{ok}]\n\n"
        f"def out(p: M.Pick) -> List<U32>:\n  match p:\n{arms}"
        "    case M.Refused{}:\n      [0]\n"
    )
    return cases_program(calls, defs=defs, returns="List<List<U32>>"), ids


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[tuple[str, str | None]]:
    text, ids = _bend_program(_cases())
    raw = bend_cases("strategy_selection", text, model=MODEL)
    names = {v: k for k, v in ids.items()}
    return [("Refused", None) if r == [0] else (TAGS[r[0] - 1], names[r[1]]) for r in raw]


def test_factory_matches_the_proven_ladder(bend_side, monkeypatch) -> None:
    assert_agrees(_cases(), lambda c: _python_pick(c, monkeypatch), bend_side, show=3)


def test_cases_cover_every_route(bend_side) -> None:
    """Each route is taken, and explicit-wins is exercised with a resolvable mode beside it."""
    tags = {tag for tag, _ in bend_side}
    assert tags == {*TAGS, "Refused"}
    both = [
        b
        for c, b in zip(_cases(), bend_side, strict=True)
        if c[0] and c[1] in TABLE and b == ("Refused", None)
    ]
    assert both, "no case where a failing strategy_class sits beside a valid training_mode"
    broken = [b for c, b in zip(_cases(), bend_side, strict=True) if (c[0] or c[1]) == BROKEN_KEY]
    assert broken and set(broken) == {("Refused", None)}, "a broken table entry must refuse"
    assert any(c[0] == "" for c in _cases()), "no empty-string strategy_class reached Python"
    rows = list(zip(_cases(), bend_side, strict=True))
    broken_plugin = [
        b for c, b in rows if c[0] in c[2] and c[0] not in c[3] and c[0] not in TABLE and not c[1]
    ]
    assert broken_plugin and set(broken_plugin) == {("Refused", None)}, (
        "an unimportable plugin with no training_mode beside it"
    )
    agreeing = [b for c, b in rows if c[0] and c[1] and _agree(c) and b != ("Refused", None)]
    assert agreeing, "no accepted strategy_class beside a training_mode naming the same class"
    loads_alone = [c for c, b in rows if c[0] and c[1] in TABLE and not _agree(c)]
    assert any(_bend_alone(c) != ("Refused", None) for c in loads_alone), (
        "no conflicting training_mode beside a strategy_class that loads on its own"
    )


@pytest.mark.parametrize("config", [SimpleNamespace(), SimpleNamespace(training=None)])
def test_no_training_section_is_nothing_declared(config, bend_side) -> None:
    """An arm with no training section names neither rung: the model's ``select(None, None)``."""
    undeclared = [b for c, b in zip(_cases(), bend_side, strict=True) if not c[0] and not c[1]]
    assert undeclared and set(undeclared) == {("Refused", None)}
    with pytest.raises(ConfigurationError):
        sf.TrainingStrategyFactory().get_strategy_class(config)


def _bend_alone(case: Case) -> tuple[str, str | None]:
    """The pick strategy_class gets with no training_mode beside it (route coverage only)."""
    sc, _, plug, pok, imp = case
    if sc in TABLE:
        return ("Refused", None) if sc == BROKEN_KEY else ("ByTable", sc)
    if sc in plug:
        return ("ByPlugin", sc) if sc in pok else ("Refused", None)
    return ("ByPath", sc) if sc in imp else ("Refused", None)


def _mode_falls_back(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str | None]:
    sc, tm, plug, pok, imp = case
    first = _python_pick(case, monkeypatch)
    if first[0] == "Refused" and sc and tm:
        return _python_pick((None, tm, plug, pok, imp), monkeypatch)
    return first


def _plugin_first(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str | None]:
    sc, _, plug, _, _ = case
    if sc is not None and sc in plug:
        return ("ByPlugin", sc)
    return _python_pick(case, monkeypatch)


def _plugin_import_unchecked(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str | None]:
    sc, tm, plug, _, imp = case
    return _python_pick((sc, tm, plug, plug, imp), monkeypatch)


def _mode_ignored_beside_class(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, str | None]:
    sc, tm, plug, pok, imp = case
    return _python_pick((sc, None if sc else tm, plug, pok, imp), monkeypatch)


def _table_path_unchecked(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str | None]:
    name = case[0] or case[1]
    if name == BROKEN_KEY:
        return ("ByTable", name)
    return _python_pick(case, monkeypatch)


@pytest.mark.parametrize(
    "mutant",
    [
        _mode_falls_back,
        _plugin_first,
        _table_path_unchecked,
        _plugin_import_unchecked,
        _mode_ignored_beside_class,
    ],
)
def test_planted_python_mutation_is_caught(mutant, bend_side, monkeypatch) -> None:
    assert [mutant(c, monkeypatch) for c in _cases()] != bend_side


@pytest.mark.parametrize("block", ["guided_sr", "disentangled"])
def test_a_strategy_block_the_selected_class_never_reads_is_refused(
    block: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ladder's pick is refused, as ConfigurationError, when the arm declares another
    strategy's settings block (outside the proven ladder, so pinned here in Python)."""
    monkeypatch.setattr(sf, "_load_plugin_strategy_paths", dict)
    monkeypatch.setattr(sf, "importlib", SimpleNamespace(import_module=_Module))
    key = next(k for k in sorted(TABLE) if k != BROKEN_KEY)
    factory = sf.TrainingStrategyFactory()
    plain = SimpleNamespace(strategy_class=key, training_mode=None)
    assert factory.get_strategy_class(SimpleNamespace(training=plain)).path == TABLE[key]
    declared = SimpleNamespace(strategy_class=key, training_mode=None, **{block: object()})
    with pytest.raises(ConfigurationError, match=f"training.{block} is read only by"):
        factory.get_strategy_class(SimpleNamespace(training=declared))
