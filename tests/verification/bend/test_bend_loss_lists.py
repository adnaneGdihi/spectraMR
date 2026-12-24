"""The domain-list classifier and the witness verdict match the proven Bend model.

Each case takes its inline set and per-list folding from a real strategy class
(``declared_inline_losses``, ``list_folding``), registration from the live
``LossRegistry.is_registered``, which entries are on from ``build_loss_weight_table``
(through ``declared_list_entries``, the witnesses' reader), and the legacy-baseline flag
as drawn. The Python verdict is ``unreachable_losses`` followed by ``ownership_outcome``,
exactly as ``domain_losses_reach_the_objective`` composes them.

Beside the drawn cases, every class in ``STRATEGY_CLASS_PATHS`` gets two fixed cases of its
own (``_class_cases``), so no class is judged only when a draw happens to pick its ownership.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.infrastructure.training.strategies.loss_folding import (
    LOSS_LISTS,
    declared_inline_losses,
    list_folding,
    unreachable_losses,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
    UNDECLARED_OWNERSHIP_BASELINE,
    declared_list_entries,
    ownership_outcome,
)
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.models.losses.registry import LossRegistry
from spectramr.models.losses.weights import canonical_loss_name

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "contribute" / "loss_lists" / "model.bend"
N_CASES = 300
REACHES, LOST, UNVERIFIED, OFF = 0, 1, 2, 3
PASS, WARN, FAIL = 0, 1, 2
_OUTCOME = {None: PASS, Severity.WARNING: WARN, Severity.ERROR: FAIL}

Ownership = tuple[frozenset[str], tuple[tuple[str, bool | None], ...]]
Case = tuple[list[tuple[str, str, float]], Ownership, bool]


@functools.cache
def _classes() -> dict[str, type]:
    """Every strategy class the factory can build, by class name."""
    out: dict[str, type] = {}
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        out[name] = getattr(__import__(module, fromlist=[name]), name)
    return out


def _ownership(cls: type) -> Ownership:
    inline = declared_inline_losses(cls) or frozenset()
    return inline, tuple(sorted(list_folding(cls).items()))


@functools.cache
def _ownerships() -> list[Ownership]:
    """Every distinct (inline, per-list folding) a real strategy class declares."""
    return sorted({_ownership(cls) for cls in _classes().values()}, key=repr)


def _class_cases() -> list[tuple[str, Case]]:
    """Two fixed cases per strategy class, each judged with that class's live declarations.

    The clean case declares, on every list, an inline name (when the class has one) and a
    registered name it does not compute inline; the probe case adds an unregistered name
    and a zero-weight entry. ``legacy`` is the class's own baseline membership.
    """
    registered = sorted(LossRegistry.list_available())
    out: list[tuple[str, Case]] = []
    for name, cls in _classes().items():
        inline, folding = _ownership(cls)
        outside = [n for n in registered if canonical_loss_name(n) not in inline]
        clean = [
            (lst, n, 1.0)
            for i, lst in enumerate(LOSS_LISTS)
            for n in [*sorted(inline)[:1], outside[i]]
        ]
        probe = [*clean, *((lst, f"not_a_loss_{i}", 1.0) for i, lst in enumerate(LOSS_LISTS))]
        probe.append(("image_losses", outside[len(LOSS_LISTS)], 0.0))
        legacy = name in UNDECLARED_OWNERSHIP_BASELINE
        out += [(name, (case, (inline, folding), legacy)) for case in (clean, probe)]
    return out


def _all_cases() -> list[Case]:
    return _cases() + [case for _, case in _class_cases()]


def _name_pool() -> list[str]:
    names = sorted(LossRegistry.list_available())
    aliases = sorted(getattr(LossRegistry, "_aliases", {}))
    inline = sorted({n for inl, _ in _ownerships() for n in inl})
    junk = ["not_a_loss", "hfen_typo", "ssim_v2", "kspace_l9", "lpips_net"]
    return names[:40] + aliases[:20] + inline + ["mae", "mse", "ssdu_normalized", *junk]


def _cases(seed: int = 0) -> list[Case]:
    rng = random.Random(seed)
    pool, owners = _name_pool(), _ownerships()
    out: list[Case] = []
    for _ in range(N_CASES):
        weight: dict[str, float] = {}  # one weight per canonical name, or the table refuses
        entries = []
        for _ in range(rng.randint(0, 6)):
            name = rng.choice(pool)
            w = weight.setdefault(canonical_loss_name(name), rng.choice([0.0, 0.5, 1.0, 1.0]))
            entries.append((rng.choice(LOSS_LISTS), name, w))
        out.append((entries, rng.choice(owners), rng.random() < 0.5))
    return out


def _settings(entries: list[tuple[str, str, float]]) -> SimpleNamespace:
    lists: dict[str, list] = {n: [] for n in LOSS_LISTS}
    for lst, name, w in entries:
        lists[lst].append({"name": name, "weight": w})
    return SimpleNamespace(losses=SimpleNamespace(**lists))


def _fold(state: bool | None) -> str:
    return {True: "M.Folds{}", False: "M.Drops{}", None: "M.Unknown{}"}[state]


def _bend_program(cases: list[Case]) -> str:
    calls = []
    for entries, (inline, folding), legacy in cases:
        fold = dict(folding)
        table_on = {lst: declared_list_entries(_settings(entries), lst) for lst in LOSS_LISTS}
        ids: dict[str, int] = {}
        for canon in [canonical_loss_name(n) for _, n, _ in entries] + sorted(inline):
            ids.setdefault(canon, len(ids))
        inl = "[" + ", ".join(str(ids[c]) for c in sorted(inline)) + "]"
        vs = [
            f"M.verdict(M.Entry{{{i}, {ids[canonical_loss_name(n)]}, "
            f"{bend_bool(LossRegistry.is_registered(n))}, {_fold(fold[lst])}, "
            f"{bend_bool(n in table_on[lst])}}}, {inl})"
            for i, (lst, n, _) in enumerate(entries)
        ]
        calls.append(f"row([{', '.join(vs)}], {bend_bool(legacy)})")
    return cases_program(calls, defs=_DEFS, returns="List<List<U32>>")


_DEFS = (
    "def out(v: M.Verdict) -> U32:\n  match v:\n"
    f"    case M.Reaches{{}}:\n      {REACHES}\n    case M.Dropped{{}}:\n      {LOST}\n"
    f"    case M.Unverified{{}}:\n      {UNVERIFIED}\n    case M.Off{{}}:\n      {OFF}\n\n"
    "def outs(vs: +List<M.Verdict>) -> List<U32>:\n  match vs:\n"
    "    case Nil{}:\n      []\n    case Con{+h, +t}:\n      out(h) <> outs(t)\n\n"
    "def outcome(o: M.Outcome) -> U32:\n  match o:\n"
    f"    case M.Passes{{}}:\n      {PASS}\n    case M.Warns{{}}:\n      {WARN}\n"
    f"    case M.Fails{{}}:\n      {FAIL}\n\n"
    "def row(+vs: +List<M.Verdict>, +legacy: Bool) -> List<U32>:\n"
    "  outcome(M.report(vs, legacy)) <> outs(vs)\n"
)


def _python_side(
    case: Case,
    classify: Callable[..., tuple] = unreachable_losses,
    judge: Callable[[bool, bool, bool], Severity | None] = ownership_outcome,
    active: Callable[..., list[str]] = declared_list_entries,
) -> list[int]:
    entries, (inline, folding), legacy = case
    settings = _settings(entries)
    on = {lst: active(settings, lst) for lst in LOSS_LISTS}
    judged = [(lst, n) for lst, n, _ in entries if n in on[lst]]
    lost, unverified = classify(judged, inline, dict(folding), LossRegistry.is_registered)
    lost, unverified = list(lost), list(unverified)
    verdicts = []
    for lst, n, _ in entries:
        if n not in on[lst]:
            verdicts.append(OFF)
        elif (lst, n) in lost:
            lost.remove((lst, n))
            verdicts.append(LOST)
        elif (lst, n) in unverified:
            unverified.remove((lst, n))
            verdicts.append(UNVERIFIED)
        else:
            verdicts.append(REACHES)
    found_lost, found_unverified = LOST in verdicts, UNVERIFIED in verdicts
    return [_OUTCOME[judge(found_lost, found_unverified, legacy)], *verdicts]


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[list[int]]:
    return bend_cases("loss_lists", _bend_program(_all_cases()), model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(_all_cases(), _python_side, bend_side, show=3)


def test_cases_cover_every_verdict_and_outcome(bend_side) -> None:
    assert {v for row in bend_side for v in row[1:]} == {REACHES, LOST, UNVERIFIED, OFF}
    assert {row[0] for row in bend_side} == {PASS, WARN, FAIL}


def _class_rows(bend_side: list[list[int]]) -> list[tuple[str, list[int]]]:
    names = [name for name, _ in _class_cases()]
    return list(zip(names, bend_side[len(_cases()) :], strict=True))


def test_every_strategy_class_is_judged(bend_side) -> None:
    """Each class the factory builds has its own cases, and the proven model agrees on them."""
    assert {name for name, _ in _class_rows(bend_side)} == set(_classes())


def test_unverified_warns_only_for_the_baseline(bend_side) -> None:
    """An undeclared list is a WARNING on the baseline and a refusal everywhere else."""
    clean = _class_rows(bend_side)[::2]
    warned = sorted(name for name, row in clean if row[0] == WARN)
    assert set(warned) <= UNDECLARED_OWNERSHIP_BASELINE, warned
    legacy = UNDECLARED_OWNERSHIP_BASELINE
    silent = [
        name
        for name, row in clean
        if UNVERIFIED in row[1:]
        and row[0] != (FAIL if LOST in row[1:] or name not in legacy else WARN)
    ]
    assert not silent, silent


def _unverified_passes(lost, unverified, legacy):
    """The witnesses as they stood: an unverified entry was a passing INFO line."""
    return Severity.ERROR if lost else None


def _legacy_ignored(lost, unverified, legacy):
    return ownership_outcome(lost, unverified, True)


def _ignores_registration(entries, inline, folding, is_registered):
    return unreachable_losses(entries, inline, folding, lambda _n: True)


def _list_blind(entries, inline, folding, is_registered):
    folds_any = any(v for v in folding.values())
    return unreachable_losses(entries, inline, dict.fromkeys(folding, folds_any), is_registered)


def _zero_weight_judged(settings, list_name):
    return [e["name"] for e in getattr(settings.losses, list_name)]


@pytest.mark.parametrize(
    "mutant",
    [
        {"judge": _unverified_passes},
        {"judge": _legacy_ignored},
        {"classify": _ignores_registration},
        {"classify": _list_blind},
        {"active": _zero_weight_judged},
    ],
    ids=[
        "unverified_passes",
        "legacy_ignored",
        "ignores_registration",
        "list_blind",
        "zero_judged",
    ],
)
def test_planted_python_mutation_is_caught(mutant, bend_side) -> None:
    assert [_python_side(c, **mutant) for c in _all_cases()] != bend_side
