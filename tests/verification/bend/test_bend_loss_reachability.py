"""The witness and the fold decide exactly what the proven Bend model decides.

The Bend proof covers the model; this test closes the gap to the Python that runs. Each
case's inline set and fold flag come from a real strategy class (``declared_inline_losses``,
``list_folding``, the witness reader), registration from the live ``LossRegistry.is_registered``,
names from the live registry (aliases included, so canonicalisation is the real one), and
declared weights from ``build_loss_weight_table`` over a drawn ``image_losses`` block and
warm-up window. Every weight the fold applies is compared, as a number, with the table value
or the scheduled one, at iterations drawn on both sides of the window.

Beside the drawn cases, every class in ``STRATEGY_CLASS_PATHS`` is judged on its own: a
declared class gets a witness case (also run through the real ``loss_ownership_defect``)
and, when it folds, a fold case; an undeclared class must be unverified, a WARNING only on
``UNDECLARED_OWNERSHIP_BASELINE``.
"""

from __future__ import annotations

import functools
import json
import random
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool

from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_inline_losses,
    fold_weights,
    list_folding,
    unreachable_image_losses,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
    UNDECLARED_OWNERSHIP_BASELINE,
    loss_ownership_defect,
    ownership_outcome,
)
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
    ADVERSARIAL_REGULARIZATION_LOSSES,
)
from spectramr.models.losses.registry import LossRegistry
from spectramr.models.losses.weights import (
    LEGACY_WARMUP_LOSSES,
    LossWeightTable,
    build_loss_weight_table,
    canonical_loss_name,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "contribute" / "loss_reachability" / "model.bend"
N_CASES = 300
RAISE = "RAISE"
WEIGHTS = (0.0, 0.1, 0.5, 1.0, 2.0)

Ownership = tuple[frozenset[str], bool]


@functools.cache
def _classes() -> dict[str, type]:
    """Every strategy class the factory can build, by class name."""
    out: dict[str, type] = {}
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        out[name] = getattr(__import__(module, fromlist=[name]), name)
    return out


def _owned(cls: type) -> Ownership | None:
    inline, folds = declared_inline_losses(cls), list_folding(cls)["image_losses"]
    return None if inline is None or folds is None else (inline, folds)


@functools.cache
def _ownerships() -> list[Ownership]:
    """Every distinct (inline, folds) pair a real strategy class declares."""
    found = {o for cls in _classes().values() if (o := _owned(cls)) is not None}
    return sorted(found, key=lambda o: (sorted(o[0]), o[1]))


def _outside(inline: frozenset[str]) -> list[str]:
    """Registered names the class does not compute inline and the witness may fold."""
    return [
        n
        for n in sorted(LossRegistry.list_available())
        if canonical_loss_name(n) not in inline and n not in ADVERSARIAL_REGULARIZATION_LOSSES
    ]


def _name_pool(gated: bool = False) -> list[str]:
    names = sorted(LossRegistry.list_available())
    aliases = sorted(getattr(LossRegistry, "_aliases", {}))
    inline = sorted({n for inl, _ in _ownerships() for n in inl})
    extra = ["mae", "mse", "pre_dc_kspace", "not_a_loss"]
    # The fold draws the warm-up-gated names too; the witness keeps its own draws.
    held = sorted(LEGACY_WARMUP_LOSSES) if gated else []
    return names[:40] + aliases[:20] + inline + extra + held


# --- the witness: unreachable_image_losses ------------------------------------------

ReachCase = tuple[list[str], frozenset[str], bool]


def _reach_cases(seed: int = 0) -> list[ReachCase]:
    rng = random.Random(seed)
    pool, owners = _name_pool(), _ownerships()
    out = []
    for _ in range(N_CASES):
        inline, folds = rng.choice(owners)
        out.append(([rng.choice(pool) for _ in range(rng.randint(0, 6))], inline, folds))
    out += [c for cases in _alias_cases().values() for c in cases]
    return out + [case for _, case in _class_reach_cases()]


def _class_reach_cases() -> list[tuple[str, ReachCase]]:
    """One witness case per declared class: an inline name, a foldable one, an unknown one."""
    out = []
    for name, cls in _classes().items():
        owned = _owned(cls)
        if owned is not None:
            inline, folds = owned
            names = [*sorted(inline)[:1], _outside(inline)[0], "not_a_loss"]
            out.append((name, (names, inline, folds)))
    return out


#: Spellings that reach an inline term only through canonicalisation. The draws above hit
#: them by chance, and after #3984 reshuffled the draws none did, so each is planted per
#: ownership rather than sampled.
ALIAS_SHAPES: dict[str, Callable[[str], list[str]]] = {
    "upper-case name": lambda canon: [canon.upper()],
    "lambda_ prefix": lambda canon: [f"lambda_{canon}"],
}


def _alias_cases() -> dict[str, list[ReachCase]]:
    out: dict[str, list[ReachCase]] = {shape: [] for shape in ALIAS_SHAPES}
    for inline, folds in _ownerships():
        for canon in sorted(inline):
            for shape, spell in ALIAS_SHAPES.items():
                names = [n for n in spell(canon) if n != canon and canonical_loss_name(n) == canon]
                if names:
                    out[shape].append((names, inline, folds))
    return out


def _reach_call(case: ReachCase) -> str:
    names, inline, folds = case
    ids: dict[str, int] = {}
    for canon in [canonical_loss_name(n) for n in names] + sorted(inline):
        ids.setdefault(canon, len(ids))
    entries = ", ".join(
        f"M.Entry{{{i}, {ids[canonical_loss_name(n)]}, {bend_bool(LossRegistry.is_registered(n))}}}"
        for i, n in enumerate(names)
    )
    inl = ", ".join(str(ids[c]) for c in sorted(inline))
    return f"idxs(M.unreachable([{entries}], [{inl}], {bend_bool(folds)}))"


def _reach_python(case: ReachCase, fn: Callable[..., list[str]] = unreachable_image_losses):
    names, inline, folds = case
    lost = fn(names, inline, folds, LossRegistry.is_registered)
    idx, cursor = [], 0
    for name in lost:  # positions, so duplicate names stay distinguishable
        cursor = names.index(name, cursor)
        idx.append(cursor)
        cursor += 1
    return idx


# --- the fold: fold_weights ----------------------------------------------------------

FoldCase = tuple[list[str], frozenset[str], LossWeightTable, dict[str, float], int]


def _fold_cases(seed: int = 1) -> list[FoldCase]:
    """Env names, a real inline set, the weight table, a curriculum map and an iteration."""
    rng = random.Random(seed)
    pool = _name_pool(gated=True)
    folding = [inl for inl, folds in _ownerships() if folds]
    out = []
    for _ in range(N_CASES):
        env = list(dict.fromkeys(rng.choice(pool) for _ in range(rng.randint(0, 5))))
        declared_names = {canonical_loss_name(n): n for n in env if rng.random() < 0.85}
        window = rng.choice((0, 10, 1000))
        gated = None if rng.random() < 0.7 else sorted(declared_names)[: rng.randint(0, 2)]
        losses = SimpleNamespace(
            image_losses=[
                {"name": raw, "weight": rng.choice(WEIGHTS)} for raw in declared_names.values()
            ],
            reconstruction=SimpleNamespace(warmup_iterations=window, warmup_losses=gated),
        )
        sched = {canonical_loss_name(n): rng.choice(WEIGHTS) for n in env if rng.random() < 0.2}
        iteration = max(0, window + rng.choice((-window, -1, 0, 5)))
        out.append((env, rng.choice(folding), build_loss_weight_table(losses), sched, iteration))
    classes = [case for _, case in _class_fold_cases()]
    # The pool holds one spelling per loss, so a twin is planted: the fold must refuse it.
    env, inline, table, sched, iteration = classes[0]
    twin = ([*env, env[1].upper()], inline, table, sched, iteration)
    return [*out, twin, *classes]


def _class_fold_cases() -> list[tuple[str, FoldCase]]:
    """One fold case per folding class: its inline name, a weighted name, a zero-weight name."""
    out = []
    for name, cls in _classes().items():
        owned = _owned(cls)
        if owned is None or not owned[1]:
            continue
        inline = owned[0]
        live, zero = _outside(inline)[:2]
        env = [*sorted(inline)[:1], live, zero]
        losses = SimpleNamespace(
            image_losses=[
                *({"name": n, "weight": 1.0} for n in sorted(inline)[:1]),
                {"name": live, "weight": 0.5},
                {"name": zero, "weight": 0.0},
            ],
            reconstruction=SimpleNamespace(warmup_iterations=0, warmup_losses=None),
        )
        out.append((name, (env, inline, build_loss_weight_table(losses), {}, 0)))
    return out


def _w(value: float | None, ids: dict[float, int]) -> str:
    if value is None:
        return "M.Undeclared{}"
    if value == 0.0:
        return "M.ZeroWeight{}"
    return f"M.Weight{{{ids.setdefault(value, len(ids))}}}"


def _declared(table: LossWeightTable, canon: str) -> float | None:
    spec = table.get(canon)
    return None if spec is None else spec.weight


def _fold_call(case: FoldCase, ids: dict[float, int]) -> str:
    env, inline, table, sched, iteration = case
    canon_ids: dict[str, int] = {}
    for canon in [canonical_loss_name(n) for n in env] + sorted(inline):
        canon_ids.setdefault(canon, len(canon_ids))
    entries = ", ".join(
        f"M.FEntry{{{i}, {canon_ids[canonical_loss_name(n)]}, "
        f"{_w(sched.get(canonical_loss_name(n)), ids)}, "
        f"{_w(_declared(table, canonical_loss_name(n)), ids)}, "
        f"{bend_bool(table.warmup_holds(canonical_loss_name(n), iteration))}}}"
        for i, n in enumerate(env)
    )
    inl = ", ".join(str(canon_ids[c]) for c in sorted(inline))
    return f"plan(M.fold([{entries}], [{inl}], []))"


def _fold_python(case: FoldCase, fn: Callable[..., list[tuple[str, float]]] = fold_weights):
    env, inline, table, sched, iteration = case
    try:
        pairs = fn(env, inline, table, sched, iteration)
        return [[env.index(name), weight] for name, weight in pairs]
    except ValueError:
        return RAISE


# --- one Bend run for both -----------------------------------------------------------

_HELPERS = """
def idxs(es: +List<M.Entry>) -> List<U32>:
  match es:
    case Nil{}:
      []
    case Con{h, t}:
      match h:
        case M.Entry{+i, _, _}:
          i <> idxs(t)

def terms(ts: +List<M.Term>) -> List<List<U32>>:
  match ts:
    case Nil{}:
      []
    case Con{h, t}:
      match h:
        case M.Term{+i, +v}:
          [i, v] <> terms(t)

def plan(p: M.Plan) -> List<List<U32>>:
  match p:
    case M.Refused{}:
      [[4294967295]]
    case M.Folds{+ts}:
      terms(ts)
"""


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> tuple[list, list]:
    ids: dict[float, int] = {}
    reach = [_reach_call(c) for c in _reach_cases()]
    fold = [_fold_call(c, ids) for c in _fold_cases()]
    program = (
        "import Base\nimport ./model.bend as M\n" + _HELPERS + "\n"
        "def main() -> List<List<U32>> & List<List<List<U32>>>:\n"
        f"  ([{', '.join(reach)}], [{', '.join(fold)}])\n"
    )
    # Bend prints a pair as (a, b).
    reach_out, fold_out = bend_cases(
        "loss_reach", program, model=MODEL, parse=lambda pair: json.loads(f"[{pair[1:-1]}]")
    )
    value = {v: k for k, v in ids.items()}
    fold_out = [RAISE if p == [[4294967295]] else [[i, value[v]] for i, v in p] for p in fold_out]
    return reach_out, fold_out


def test_witness_matches_the_proven_model(bend_side) -> None:
    assert_agrees(_reach_cases(), _reach_python, bend_side[0], show=3)


def test_fold_applies_the_declared_weight_the_model_proves(bend_side) -> None:
    assert_agrees(_fold_cases(), _fold_python, bend_side[1], show=3)


def test_cases_cover_every_route(bend_side) -> None:
    """Without both outcomes on each route the agreement above would be vacuous."""
    reach, fold = bend_side
    assert 0 < sum(map(len, reach)) < sum(len(c[0]) for c in _reach_cases())
    assert {f for _, f in _ownerships()} == {True, False}
    assert any(p == RAISE for p in fold) and any(p not in (RAISE, []) for p in fold)
    cases = _fold_cases()
    assert any(p == [] and c[0] for p, c in zip(fold, cases, strict=True))  # zero or inline
    assert any(c[3] for c, p in zip(cases, fold, strict=True) if p not in (RAISE, []))
    held = [c for c, p in zip(cases, fold, strict=True) if p != RAISE and _held_live(c)]
    assert held, "no case puts a declared, nonzero, unscheduled term inside the warm-up gate"


def _held_live(case: FoldCase) -> bool:
    """A folded term the gate holds at this iteration whose declared weight is nonzero."""
    env, inline, table, sched, iteration = case
    return any(
        (canon := canonical_loss_name(n)) not in inline
        and canon not in sched
        and table.warmup_holds(canon, iteration)
        and _declared(table, canon)
        for n in env
    )


def test_every_strategy_class_is_judged(bend_side) -> None:
    """A declared class has its own witness case; a folding class has its own fold case."""
    reached = {name for name, _ in _class_reach_cases()}
    undeclared = {name for name, cls in _classes().items() if _owned(cls) is None}
    assert reached | undeclared == set(_classes()) and not reached & undeclared
    folding = {name for name, cls in _classes().items() if (_owned(cls) or (0, False))[1]}
    assert {name for name, _ in _class_fold_cases()} == folding
    folded = bend_side[1][-len(folding) :]
    assert all(p not in (RAISE, []) for p in folded), "a folding class applied no weight"


def test_the_real_witness_agrees_per_class(bend_side) -> None:
    """``loss_ownership_defect`` reports a loss exactly where the proven model drops one."""
    cases = _class_reach_cases()
    rows = bend_side[0][-len(cases) :]
    bad = []
    for (name, (names, _inline, _folds)), lost in zip(cases, rows, strict=True):
        message, declared = loss_ownership_defect(names, _classes()[name])
        if not declared or (message is not None) != bool(lost):
            bad.append((name, message, lost))
    assert not bad, bad[:3]


def test_an_undeclared_class_is_unverified_never_passed() -> None:
    """Undeclared ownership warns on the baseline and refuses everywhere else."""
    bad = []
    for name, cls in _classes().items():
        if _owned(cls) is not None:
            continue
        message, declared = loss_ownership_defect(["l1"], cls)
        expected = Severity.WARNING if name in UNDECLARED_OWNERSHIP_BASELINE else Severity.ERROR
        severity = ownership_outcome(False, not declared, name in UNDECLARED_OWNERSHIP_BASELINE)
        if declared or message is not None or severity is not expected:
            bad.append((name, declared, severity))
    assert not bad, bad


def _fold_ignores_registration(names, inline, folds, is_registered):
    return [n for n in names if canonical_loss_name(n) not in inline and not folds]


def _alias_not_canonicalised(names, inline, folds, is_registered):
    return [n for n in names if n not in inline and not (folds and is_registered(n))]


@pytest.mark.parametrize("mutant", [_fold_ignores_registration, _alias_not_canonicalised])
def test_planted_witness_mutation_is_caught(mutant, bend_side) -> None:
    assert [_reach_python(c, mutant) for c in _reach_cases()] != bend_side[0]


@pytest.mark.parametrize("shape", sorted(ALIAS_SHAPES))
def test_alias_shape_separates_the_plant(shape) -> None:
    """Without a discriminating case per shape the alias plant above is caught by luck."""
    cases = [c for c in _reach_cases() if c in _alias_cases()[shape]]
    assert any(_reach_python(c) != _reach_python(c, _alias_not_canonicalised) for c in cases), (
        f"no case reaches an inline term only through its {shape} spelling"
    )


def _default_weight(names, inline, table, scheduled, iteration):
    """The fold as it stood: an undeclared module folded at 1.0, twins both folded."""
    out = []
    for n in names:
        canon = canonical_loss_name(n)
        w = scheduled.get(canon, _declared(table, canon) if canon in table else 1.0)
        if canon not in inline and w:
            out.append((n, w))
    return out


def _warmup_ignored(names, inline, table, scheduled, iteration):
    """The fold as it stood: the table weight, never gated by warm-up."""
    return fold_weights(names, inline, table, scheduled, 10**9)


def _schedule_ignored(names, inline, table, scheduled, iteration):
    return fold_weights(names, inline, table, {}, iteration)


def _zero_applied(names, inline, table, scheduled, iteration):
    plan = fold_weights(names, inline, table, scheduled, iteration)
    kept = {n for n, _ in plan}
    skipped = [n for n in names if canonical_loss_name(n) not in inline and n not in kept]
    return plan + [(n, 1e-9) for n in skipped]


def _inline_folded(names, inline, table, scheduled, iteration):
    return fold_weights(names, frozenset(), table, scheduled, iteration)


@pytest.mark.parametrize(
    "mutant", [_default_weight, _warmup_ignored, _schedule_ignored, _zero_applied, _inline_folded]
)
def test_planted_fold_mutation_is_caught(mutant, bend_side) -> None:
    assert [_fold_python(c, mutant) for c in _fold_cases()] != bend_side[1]
