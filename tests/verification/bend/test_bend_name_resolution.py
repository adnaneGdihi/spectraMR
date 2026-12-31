"""Every registry resolves names exactly as the proven Bend model does.

One law set (``verification/bend/dispatch/name_resolution``) covers the loss registry
and the loss build path (``canonical_loss_name``), the metric registry, the model
factory's generator table (what ``create_generator`` builds), the strategy table and
the sampling-pattern registry (``SamplingPatternRegistry.resolve``).
Each live table is lowered to ids (canonical names plus the alias pairs, unresolved, so
Bend does the hop) and the same names are resolved by the Python seam that production
uses. A case fold is applied before the id is assigned only while the one-name baseline
still records that resolver's fold, so a fold the baseline has dropped turns this red.
The laws are conditioned on two table premises that this file asserts on the live
tables, or the agreement would rest on nothing.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, cases_program, mismatches

from tests.architecture import _name_ratchet
from tests.architecture._fitness_lib import BASELINE_DIR

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "name_resolution" / "model.bend"
N_CASES = 120
MISSES = ["not_a_name", "l1_typo", "gan_x", "", "UNKNOWN"]
BASELINE = _name_ratchet.load(BASELINE_DIR / "one_name_per_class.txt")


def _fold(*lines: str) -> Callable[[str], str]:
    """``str.lower`` while the baseline records every one of the resolver's folds."""
    return str.lower if all(f"fold {line}" in BASELINE for line in lines) else str


@dataclass(frozen=True)
class Table:
    name: str
    canon: frozenset[str]
    aliases: dict[str, str]
    fold: Callable[[str], str]  # the string op Python applies before lookup
    resolve: Callable[[str], str | None]  # the production seam, as a total function
    extra: tuple[str, ...] = ()  # queries beyond the table's own names
    dangling_ok: frozenset[str] = frozenset()  # aliases whose target is no registry name


def _loss_table() -> Table:
    from spectramr.models.losses.registry import LossRegistry as L

    def resolve(n: str) -> str | None:
        return L.canonical_name(n) if L.get_loss_class(n) is not None else None

    fold = _fold(
        "models/losses/registry.py::LossRegistry.canonical_name: name.lower()",
        "models/losses/registry.py::LossRegistry.create: name.lower()",
    )
    return Table("loss", frozenset(L._custom_losses), {}, fold, resolve)


def _loss_build_table() -> Table:
    """What the loss builder names: ``canonical_loss_name`` before the registry lookup."""
    from spectramr.models.losses.registry import LossRegistry as L
    from spectramr.models.losses.weights import NAME_ALIASES, canonical_loss_name

    lower = _fold(
        "models/losses/weights.py::canonical_loss_name: name.lower()",
        "models/losses/registry.py::LossRegistry.canonical_name: name.lower()",
    )

    def fold(n: str) -> str:
        return lower(n[len("lambda_") :] if n.startswith("lambda_") else n)

    def resolve(n: str) -> str | None:
        c = canonical_loss_name(n)
        return c if c in L._custom_losses else None

    canon = sorted(L._custom_losses)
    extra = (
        *(f"lambda_{c}" for c in canon[:: max(1, len(canon) // 20)]),
        *NAME_ALIASES,
        *(f"lambda_{k}" for k in NAME_ALIASES),
        "LAMBDA_L1",
    )
    # NAME_ALIASES maps a field spelling to a strategy-inline term, which no registry
    # class builds (canonical_loss_name's docstring); the hop then misses, by design.
    aliases = dict(NAME_ALIASES)
    return Table(
        "loss_build", frozenset(canon), aliases, fold, resolve, extra, frozenset(NAME_ALIASES)
    )


def _metric_table() -> Table:
    import spectramr.core.metrics  # noqa: F401  (registers the metrics)
    from spectramr.core.metrics.registry import MetricsRegistry as M

    def resolve(n: str) -> str | None:
        try:
            M.input_signature(n)  # same lookup as ``get``, without constructing
        except KeyError:
            return None
        return M._canonical(n)

    fold = _fold(
        "core/metrics/registry.py::MetricsRegistry._canonical: name.lower()",
        "core/metrics/registry.py::MetricsRegistry.get: name.lower()",
        "core/metrics/registry.py::MetricsRegistry.is_registered: name.lower()",
    )
    return Table("metric", frozenset(M._metrics), {}, fold, resolve)


def _model_table() -> Table:
    """The generator table ``construct_generator`` builds from."""
    from spectramr.models.construction.lookup import generator_class, generator_classes

    def resolve(n: str) -> str | None:
        return n if generator_class(n) is not None else None

    return Table("model", frozenset(generator_classes()), {}, str, resolve)


def _strategy_table() -> Table:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    class _NoImport(TrainingStrategyFactory):
        def _load_strategy_class(self, class_path: str) -> type:  # decision only
            return class_path  # type: ignore[return-value]

    factory = _NoImport()

    def resolve(n: str) -> str | None:
        training = SimpleNamespace(strategy_class=None, training_mode=n)
        try:
            return factory.get_strategy_class(SimpleNamespace(training=training))
        except ConfigurationError:
            return None

    paths = TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    return Table("strategy", frozenset(paths), {}, str, resolve)


def _sampling_table() -> Table:
    """The sampling-pattern registry: ``SamplingPatternRegistry.resolve``, then one alias hop."""
    from spectramr.infrastructure.physics.sampling.registry import _ACCELERATOR_REGISTRY
    from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry as S

    def resolve(n: str) -> str | None:
        try:
            return S.resolve(n)
        except ValueError:
            return None

    where = "fold infrastructure/physics/sampling_registry.py::SamplingPatternRegistry.resolve: "
    folded = all(
        f"{where}{op}" in BASELINE for op in ("str(name).strip()", "str(name).strip().lower()")
    )
    fold = (lambda n: n.strip().lower()) if folded else str
    extra = (" random_cartesian ", "Cartesian_VD", " poisson")
    return Table(
        "sampling", frozenset(_ACCELERATOR_REGISTRY), dict(S.ALIASES), fold, resolve, extra
    )


@pytest.fixture(scope="module")
def tables() -> list[Table]:
    return [
        _loss_table(),
        _metric_table(),
        _model_table(),
        _strategy_table(),
        _loss_build_table(),
        _sampling_table(),
    ]


def _queries(t: Table, seed: int = 0) -> list[str]:
    rng = random.Random(f"{t.name}:{seed}")
    canon, alias = sorted(t.canon), sorted(t.aliases)
    out = [rng.choice(canon) for _ in range(N_CASES // 2)]
    out += [rng.choice(alias) for _ in range(N_CASES // 4)] if alias else []
    out += [c.upper() for c in rng.sample(canon, 5)] + [n for n in MISSES if n]
    return out + list(t.extra)


def _program(tables: list[Table], queries: list[list[str]]) -> tuple[str, list[dict[str, int]]]:
    defs, calls, all_ids = [], [], []
    for i, (t, qs) in enumerate(zip(tables, queries, strict=True)):
        ids: dict[str, int] = {}
        for n in [*sorted(t.canon), *t.aliases, *t.aliases.values(), *map(t.fold, qs)]:
            ids.setdefault(n, len(ids))
        als = ", ".join(f"M.Alias{{{ids[k]}, {ids[v]}}}" for k, v in t.aliases.items())
        defs.append(
            f"def reg{i}() -> +List<U32>:\n  [{', '.join(str(ids[c]) for c in sorted(t.canon))}]\n"
        )
        defs.append(f"def als{i}() -> +List<M.Alias>:\n  [{als}]\n")
        row = ", ".join(f"out(M.resolve({ids[t.fold(q)]}, reg{i}(), als{i}()))" for q in qs)
        calls.append(f"[{row}]")
        all_ids.append(ids)
    out = (
        "def out(m: +Maybe<U32>) -> List<U32>:\n"
        "  match m:\n    case None{}:\n      []\n    case Some{+c}:\n      [c]\n\n"
    )
    text = cases_program(calls, defs=out + "\n".join(defs), returns="List<List<List<U32>>>")
    return text, all_ids


@pytest.fixture(scope="module")
def bend_side(tables, bend_cases) -> list[list[str | None]]:
    queries = [_queries(t) for t in tables]
    text, all_ids = _program(tables, queries)
    raw = bend_cases("name_resolution", text, model=MODEL)
    names = [{v: k for k, v in ids.items()} for ids in all_ids]
    return [[names[i][r[0]] if r else None for r in row] for i, row in enumerate(raw)]


def test_tables_satisfy_the_law_premises(tables) -> None:
    """Every alias target is registered, and no alias shadows another canonical name."""
    for t in tables:
        assert t.canon, f"{t.name} registry is empty; the agreement below would be vacuous"
        dangling = {
            k: v for k, v in t.aliases.items() if v not in t.canon and k not in t.dangling_ok
        }
        shadow = {k: v for k, v in t.aliases.items() if k in t.canon and v != k}
        assert not dangling, (t.name, dangling)
        assert not shadow, (t.name, shadow)


def test_python_matches_the_proven_model(tables, bend_side) -> None:
    for t, bend in zip(tables, bend_side, strict=True):
        bad = mismatches(_queries(t), t.resolve, bend)
        assert not bad, (t.name, bad[:5])


def test_cases_cover_every_route(tables, bend_side) -> None:
    for t, bend in zip(tables, bend_side, strict=True):
        qs = _queries(t)
        hops = [q for q, b in zip(qs, bend, strict=True) if b is not None and t.fold(q) != b]
        assert any(b is None for b in bend), f"{t.name}: no miss"
        assert any(b == t.fold(q) for q, b in zip(qs, bend, strict=True)), f"{t.name}: no hit"
        reachable = any(v in t.canon for v in t.aliases.values())
        assert hops or not reachable, f"{t.name}: no alias hop"


def test_metric_is_registered_agrees_with_resolution(tables) -> None:
    """``is_registered`` tests the alias table, not its target; the premise makes them agree."""
    from spectramr.core.metrics.registry import MetricsRegistry as M

    t = next(t for t in tables if t.name == "metric")
    assert all((t.resolve(q) is not None) == M.is_registered(q) for q in _queries(t))


def _sampling_miss_defaults(n: str) -> str | None:
    from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry as S

    return S.resolve(n) if n.strip().lower() in S.list_accepted() else "variable_density"


def _sampling_alias_kept(n: str) -> str | None:
    from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry as S

    return n.strip().lower() if n.strip().lower() in S.list_accepted() else None


@pytest.mark.parametrize("mutant", [_sampling_miss_defaults, _sampling_alias_kept])
def test_planted_sampling_mutation_is_caught(mutant, tables, bend_side) -> None:
    sampling = tables[5]
    assert [mutant(q) for q in _queries(sampling)] != bend_side[5]


def _loss_miss_defaults(n: str) -> str | None:
    from spectramr.models.losses.registry import LossRegistry as L

    return L.canonical_name(n) if L.get_loss_class(n) is not None else "l1"


@pytest.mark.parametrize("mutant", [_loss_miss_defaults])
def test_planted_python_mutation_is_caught(mutant, tables, bend_side) -> None:
    loss = tables[0]
    assert [mutant(q) for q in _queries(loss)] != bend_side[0]


@pytest.fixture
def stub_constructors(tables, monkeypatch):
    """Registered classes become empty stand-ins, so create/get run without building."""
    from spectramr.core.metrics.registry import MetricsRegistry as M
    from spectramr.models.losses.registry import LossRegistry as L

    monkeypatch.setattr(L, "_custom_losses", {k: type(k, (), {}) for k in L._custom_losses})
    monkeypatch.setattr(M, "_metrics", {k: type(k, (), {}) for k in M._metrics})
    return L, M


def test_the_constructing_entry_points_resolve_like_the_model(stub_constructors, tables, bend_side):
    """LossRegistry.create and MetricsRegistry.get carry their own copy of the lookup."""
    loss_registry, metric_registry = stub_constructors

    def built(make, miss: type[Exception], name: str) -> str | None:
        try:
            return type(make(name)).__name__
        except miss:
            return None

    for t, bend, make, miss in (
        (tables[0], bend_side[0], loss_registry.create, ValueError),
        # The strategy-only refusal is a selection gate after the lookup, so it is switched off.
        (tables[1], bend_side[1], partial(metric_registry.get, allow_strategy_only=True), KeyError),
    ):
        got = [built(make, miss, q) for q in _queries(t)]
        bad = [(q, g, b) for q, g, b in zip(_queries(t), got, bend, strict=True) if g != b]
        assert not bad, (t.name, bad[:5])


def _build_keeps_field_prefix(n: str) -> str | None:
    from spectramr.models.losses.registry import LossRegistry as L

    c = L.canonical_name(n)
    return c if c in L._custom_losses else None


def test_planted_build_path_mutation_is_caught(tables, bend_side) -> None:
    build = tables[4]
    assert [_build_keeps_field_prefix(q) for q in _queries(build)] != bend_side[4]


def test_construct_generator_builds_the_class_the_table_names(tables, bend_side, monkeypatch):
    """The production build path, with each class swapped for an empty stand-in."""
    from spectramr.models.construction.construct import construct_generator
    from spectramr.models.construction.lookup import generator_classes
    from spectramr.models.errors import ModelCreationError
    from spectramr.models.registry import MODEL_REGISTRY

    stand_ins = {
        n: type(f"StandIn_{n}", (), {"__init__": lambda self, **kw: None})
        for n in generator_classes()
    }
    for name, cls in stand_ins.items():
        monkeypatch.setitem(MODEL_REGISTRY, name, {**MODEL_REGISTRY[name], "class": cls})
    queried = dict(zip(_queries(tables[2]), bend_side[2], strict=True))
    built = [q for q, b in queried.items() if b is not None]
    assert built
    assert all(type(construct_generator(q)) is stand_ins[q] for q in built)
    for q in (q for q, b in queried.items() if b is None):
        with pytest.raises(ModelCreationError):
            construct_generator(q)
