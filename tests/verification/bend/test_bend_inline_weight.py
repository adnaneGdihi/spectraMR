"""The inline-term weight a strategy applies matches the proven Bend model (wave B1, F3).

``_live_or_static_weight`` decides the weight of a term a strategy computes inline when
``losses.*`` and the strategy's training block can both declare it. Each case takes the
table from ``build_loss_weight_table``: the F3 arms' real ``losses`` blocks (the field
cocycle arms of findings B6-6/B6-7, with their real ``training.field_cocycle`` values and
one perturbed block value per declared term), plus drawn blocks. The live weight is the
real ``_live_loss_weight`` at a drawn iteration and schedule. Python mutants replay the
F3 defect shapes: the block read alone, the declared value applied without its schedule,
and a disagreement that falls through to one surface instead of refusing.
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import random
import shutil
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from bend_toolchain import BEND_ROOT, REPO

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
    FieldCocycleTranslationStrategy,
)
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_inline_losses,
    drop_inline,
    fold_weights,
    list_folding,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.losses.registry import LossRegistry
from spectramr.models.losses.weights import (
    LossWeightTable,
    build_loss_weight_table,
    canonical_loss_name,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "contribute" / "inline_weight" / "model.bend"
N_CASES = 300
RAISE = "RAISE"
WEIGHTS = (0.0, 0.1, 0.5, 1.0, 2.0)

#: The F3 arms (B6-6, B6-7) whose strategy weighs inline terms on two surfaces, and the
#: ``training.field_cocycle`` field per term; ``l1``'s block value is the literal 1.0.
F3_ARMS = ("field_cocycle_anyfield", "field_cocycle_ablate_cocycle")
F3_TERMS: dict[str, str | float] = {
    "l1": 1.0,
    "latent_cycle": "latent_cycle_weight",
    "cocycle_consistency": "cocycle_weight",
    "field_identity": "identity_weight",
    "adversarial": "adversarial_weight",
}

# (term, table, block value, schedule, iteration)
Case = tuple[str, LossWeightTable, float, dict[str, float], int]


@functools.cache
def _arm_cases() -> list[Case]:
    out = []
    for arm in F3_ARMS:
        path = REPO / "experiments" / "inprogress" / "mrixfields2026" / "task3" / f"{arm}.yaml"
        settings = TrainingSettings.from_yaml(str(path))
        table = build_loss_weight_table(settings.losses)
        block = settings.training.field_cocycle
        for term, source in F3_TERMS.items():
            static = source if isinstance(source, float) else float(getattr(block, source))
            out += [(term, table, static, {}, it) for it in (0, 3000)]
            declared = table.get(canonical_loss_name(term))
            if declared is not None:  # the B6-6 shape: the block says another value
                out.append((term, table, declared.weight + 0.25, {}, 0))
    return out


@functools.cache
def _drawn_cases(seed: int = 3) -> list[Case]:
    rng = random.Random(seed)
    pool = [*sorted(LossRegistry.list_available())[:30], "l1", "ssim", "cocycle_consistency"]
    out = []
    for _ in range(N_CASES):
        names = list(dict.fromkeys(rng.choice(pool) for _ in range(rng.randint(1, 4))))
        canon = {canonical_loss_name(n): n for n in names}
        window = rng.choice((0, 10))
        losses = SimpleNamespace(
            image_losses=[{"name": n, "weight": rng.choice(WEIGHTS)} for n in canon.values()],
            reconstruction=SimpleNamespace(warmup_iterations=window, warmup_losses=None),
        )
        table = build_loss_weight_table(losses)
        term = rng.choice([*names, "field_identity"])
        declared = table.get(canonical_loss_name(term))
        static = declared.weight if declared and rng.random() < 0.6 else rng.choice(WEIGHTS)
        sched = {canonical_loss_name(term): rng.choice(WEIGHTS)} if rng.random() < 0.2 else {}
        out.append((term, table, static, sched, rng.choice((0, window + 1))))
    return out


def _cases() -> list[Case]:
    return _arm_cases() + _drawn_cases()


def _stub(case: Case) -> SimpleNamespace:
    _term, table, _static, sched, iteration = case
    stub = SimpleNamespace(
        _weight_table=table,
        loop_state=SimpleNamespace(iteration=iteration, loss_weight_overrides=sched),
        _adversarial_disabled=False,
    )
    stub._live_loss_weight = functools.partial(BaseTrainingStrategy._live_loss_weight, stub)
    stub._live_weight_is_declared = functools.partial(
        BaseTrainingStrategy._live_weight_is_declared, stub
    )
    stub._scheduled = functools.partial(FieldCocycleTranslationStrategy._scheduled, stub)
    stub._live_or_static_weight = functools.partial(
        BaseTrainingStrategy._live_or_static_weight, stub
    )
    return stub


def _live(case: Case) -> float:
    return _stub(case)._live_loss_weight(case[0])


def _python(case: Case, fn: Callable[..., float] = BaseTrainingStrategy._live_or_static_weight):
    term, _table, static, _sched, _it = case
    try:
        return fn(_stub(case), term, static)
    except ConfigurationError:
        return RAISE


def _call(case: Case, ids: dict[float, int]) -> str:
    term, table, static, _sched, _it = case
    spec = table.get(canonical_loss_name(term))
    decl = (
        "M.Undeclared{}"
        if spec is None
        else f"M.Declared{{{ids.setdefault(spec.weight, len(ids))}}}"
    )
    # The live weight is read only for a declared term; the live reader refuses an undeclared one.
    live_w = static if spec is None else _live(case)
    s, live = ids.setdefault(static, len(ids)), ids.setdefault(live_w, len(ids))
    return f"out(M.weigh({decl}, {s}, {live}))"


@pytest.fixture(scope="module")
def bend_side(tmp_path_factory, run_bend) -> list:
    work: Path = tmp_path_factory.mktemp("inline_weight")
    shutil.copy(MODEL, work / "model.bend")
    ids: dict[float, int] = {}
    calls = [_call(c, ids) for c in _cases()]
    (work / "cases.bend").write_text(
        "import Base\nimport ./model.bend as M\n\n"
        "def out(a: M.Applied) -> U32:\n  match a:\n"
        "    case M.Refused{}:\n      4294967295\n    case M.Applies{+w}:\n      w\n\n"
        f"def main() -> List<U32>:\n  [{', '.join(calls)}]\n"
    )
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    value = {v: k for k, v in ids.items()}
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    return [RAISE if r == 4294967295 else value[r] for r in raw]


def test_inline_weight_matches_the_proven_model(bend_side) -> None:
    rows = zip(_cases(), bend_side, strict=True)
    bad = [(c, p, b) for c, b in rows if (p := _python(c)) != b]
    assert not bad, bad[:3]


def test_cases_cover_every_route(bend_side) -> None:
    """Refusal, the live weight differing from the block, and block-only, from the arms too."""
    arms = len(_arm_cases())
    for rows, cases in ((bend_side[:arms], _cases()[:arms]), (bend_side, _cases())):
        assert RAISE in rows
        undeclared = [c[1].get(canonical_loss_name(c[0])) is None for c in cases]
        assert any(u and r != RAISE for u, r in zip(undeclared, rows, strict=True))
        assert any(not u and r != RAISE for u, r in zip(undeclared, rows, strict=True))
    assert any(r != RAISE and r != c[2] for r, c in zip(bend_side, _cases(), strict=True))


def _block_only(self, name, static):
    """Before #4072 (B3-14, B6-7, B9-13): the training block's value, losses.* unread."""
    return static


def _declared_static(self, name, static):
    """The declared value applied without its warm-up and schedule (B3-14)."""
    spec = self._weight_table.get(canonical_loss_name(name))
    if spec is None:
        return static
    if abs(spec.weight - static) > 1e-12:
        raise ConfigurationError(name)
    return spec.weight


def _losses_wins(self, name, static):
    """Two owners, losses.* silently preferred on a disagreement (B6-6)."""
    if canonical_loss_name(name) in self._weight_table:
        return self._live_loss_weight(name)
    return static


def _undeclared_zero(self, name, static):
    """The block declaration dropped: an undeclared term weighs 0.0."""
    return self._live_loss_weight(name)


@pytest.mark.parametrize("mutant", [_block_only, _declared_static, _losses_wins, _undeclared_zero])
def test_planted_python_mutation_is_caught(mutant, bend_side) -> None:
    assert [_python(c, mutant) for c in _cases()] != bend_side


def test_field_cocycle_term_weight_matches_the_proven_model(bend_side) -> None:
    """A curriculum override on a term losses.* does not declare is the strategy's own extension."""
    keep = [
        i
        for i, c in enumerate(_cases())
        if not (c[3] and c[1].get(canonical_loss_name(c[0])) is None)
    ]
    rows = [(i, _python(_cases()[i], FieldCocycleTranslationStrategy._term_weight)) for i in keep]
    bad = [(_cases()[i][0], _cases()[i][2], p, bend_side[i]) for i, p in rows if p != bend_side[i]]
    assert not bad, bad[:5]


# --- weighed inline and folded: the F3 "applied twice" shape -------------------------

_INLINE_READERS = {"_live_loss_weight", "_live_or_static_weight", "_term_weight"}

#: Classes that weigh a registered term inline, fold image_losses, and leave the term off
#: inline_losses: declaring it in image_losses adds it twice. None remain (B1-2 fixed).
_DOUBLE_COUNTED: set[str] = set()


def _literal(node: ast.AST | None) -> set[str]:
    is_name = isinstance(node, ast.Constant) and isinstance(node.value, str)
    return {node.value} if is_name else set()


def _weighed_names(tree: ast.AST) -> set[str]:
    """Literal loss names ``tree`` passes to a weight reader or gives an engine ``Term``."""
    found: set[str] = set()
    for node in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        if isinstance(node.func, ast.Attribute) and node.func.attr in _INLINE_READERS:
            found |= _literal(node.args[0] if node.args else None)
        elif isinstance(node.func, ast.Name) and node.func.id == "Term":
            named = next((k.value for k in node.keywords if k.arg == "weight"), None)
            found |= _literal(node.args[2] if len(node.args) > 2 else named)
    return found


def _step_helpers(tree: ast.AST, module: Any) -> list[Any]:
    """The ``*_step(s)`` module functions that ``tree`` names: a strategy's split-out terms."""
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    helpers = (getattr(module, name, None) for name in sorted(names))
    return [
        h for h in helpers if inspect.isfunction(h) and h.__module__.endswith(("_step", "_steps", "listed_loss_build"))
    ]


def _inline_weighed(cls: type) -> set[str]:
    """Literal term names the code ``cls`` runs weighs inline; an overridden method is skipped."""
    found: set[str] = set()
    plan = getattr(cls, "_plan_step", None)
    # A ``_plan_step`` that builds its own terms never reaches the default ``_own_terms``.
    reaches = plan is None or {"_own_terms", "super"} & set(plan.__code__.co_names)
    replaced: set[str] = set() if reaches else {"_own_terms"}
    for klass in cls.__mro__[:-1]:
        try:
            body = ast.parse(textwrap.dedent(inspect.getsource(klass))).body[0].body
        except (OSError, TypeError):
            continue
        for node in body:
            bound = node.targets[0] if isinstance(node, ast.Assign) else node
            name = getattr(bound, "name", None) or getattr(bound, "id", None)
            if name in replaced:
                continue
            found |= _weighed_names(node)
            for helper in _step_helpers(node, sys.modules[klass.__module__]):
                found |= _weighed_names(ast.parse(inspect.getsource(helper)))
            calls_super = any(isinstance(n, ast.Name) and n.id == "super" for n in ast.walk(node))
            if name and not calls_super:
                replaced.add(name)
    return found


@functools.cache
def _folding_readers() -> dict[str, tuple[frozenset[str], list[str]]]:
    """Folding classes that weigh a registered term inline: (inline set, those terms)."""
    out = {}
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        cls = getattr(__import__(module, fromlist=[name]), name)
        terms = sorted(n for n in _inline_weighed(cls) if LossRegistry.is_registered(n))
        if terms and list_folding(cls)["image_losses"]:
            out[name] = (declared_inline_losses(cls) or frozenset(), terms)
    return out


def test_the_reader_scan_sees_the_inline_terms() -> None:
    """One class per shape: a reader call, a ``Term`` key, a split-out step, an assigned one."""
    assert "marker_corruption" in _folding_readers()["IBVFTrainingStrategy"][1]
    assert _folding_readers()["ConcreteVFADMMStrategy"][1] == ["marker_corruption"]
    assert {"l1", "ssim", "hfen"} <= set(_folding_readers()["ConcreteDistillationStrategy"][1])
    assert {"MRSQuantificationStrategy", "PerfusionKineticMappingStrategy"} <= set(
        _folding_readers()
    )


@pytest.mark.parametrize(
    "name",
    sorted(_folding_readers()),
)
def test_a_term_weighed_inline_is_never_folded(name: str) -> None:
    """Declared in image_losses, a term the strategy weighs inline must not fold as well."""
    inline, terms = _folding_readers()[name]
    losses = SimpleNamespace(
        image_losses=[{"name": n, "weight": 1.0} for n in terms],
        reconstruction=SimpleNamespace(warmup_iterations=0, warmup_losses=None),
    )
    plan = fold_weights(terms, inline, build_loss_weight_table(losses), {}, 0)
    assert not plan, f"{name} weighs {[n for n, _ in plan]} inline and folds them too"


@pytest.mark.parametrize("name", sorted(_folding_readers()))
def test_the_runtime_hand_off_drops_the_inline_terms(name: str) -> None:
    """The loss dict a strategy hands its computer never carries a term it weighs inline."""
    path = next(
        p for p in TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values() if p.endswith(f".{name}")
    )
    module, attr = path.rsplit(".", 1)
    cls = getattr(__import__(module, fromlist=[attr]), attr)
    other = next(n for n in ("ssim", "hfen", "lpips") if n not in _folding_readers()[name][0])
    built = {t: object() for t in _folding_readers()[name][1]} | {other: object()}
    assert set(drop_inline(built, cls)) == {other}


def test_drop_inline_keeps_a_term_the_class_does_not_declare() -> None:
    """Planted: an empty inline set hands every term on (the pre-fix VF-ADMM shape)."""
    planted = type("Planted", (), {"inline_losses": frozenset()})
    kept = drop_inline({"marker_corruption": 1, "ssim": 2}, planted)
    assert set(kept) == {"marker_corruption", "ssim"}
