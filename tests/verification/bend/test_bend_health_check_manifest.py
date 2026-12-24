"""ConfigHealthChecker's run manifest matches the proven audit model on every planted case.

Each case is the live checker's source, ledger and allowlist with at most a few planted
violations: a call repeated, dropped, swapped or pointed at no method; an allowlisted
check that runs or is gone; an emitted name renamed or dropped from the ledger; a
FATAL_HEALTH_CHECKS entry nothing emits. The facts are read by the production extractors
(``meta_orphan_checks.invoked_check_sequence`` and ``defined_check_methods``,
``check_health_check_names.collect`` / ``fatal_names`` / ``_parse_ledger``). The orphan and
stale components are compared with ``meta_orphan_checks.orphan_verdict`` and the names and
fatal components with ``check_health_check_names.violations``. Repetition, order and unknown
calls have no Python decider, so on those the Bend side is compared with the planted truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from bend_toolchain import assert_agrees, assert_covers, cases_program, caught
from health_check_manifest_harness import (
    CASES,
    DEFINED,
    FIELDS,
    INERT,
    MANIFEST,
    MODEL,
    Case,
    _plant,
    names_gate,
    orphans,
)

pytestmark = pytest.mark.formal


@dataclass(frozen=True)
class Facts:
    calls: list[str]
    emitted: set[str]
    mapping: dict[str, list[str]]
    ledger: dict[str, list[str]]
    fatal: list[str]


def _facts(case: Case, sequence=orphans.invoked_check_sequence) -> Facts:
    mapping, unresolved = names_gate.collect(case.module)
    assert not unresolved, unresolved
    return Facts(
        calls=sequence(case.run),
        emitted={n for v in mapping.values() for n in v},
        mapping=mapping,
        ledger=names_gate._parse_ledger(case.ledger),
        fatal=names_gate.fatal_names(case.module),
    )


def _python_side(case: Case, *, verdict=orphans.orphan_verdict, violations=names_gate.violations):
    f = _facts(case)
    orphaned, stale = verdict(DEFINED, set(f.calls), set(case.inert))
    twice, unknown, reordered = case.truth
    return (
        twice,
        bool(orphaned),
        unknown,
        bool(stale),
        reordered,
        bool(violations(f.mapping, [], [], f.ledger)),
        bool(violations(f.mapping, [], f.fatal, f.mapping)),
    )


def _ids(xs, table: dict[str, int]) -> str:
    return "[" + ", ".join(str(table[x]) for x in xs) + "]"


def _call(case: Case, sequence=orphans.invoked_check_sequence) -> str:
    f = _facts(case, sequence)
    ledger = {n for v in f.ledger.values() for n in v}
    methods = {m: i for i, m in enumerate(sorted({*DEFINED, *case.inert, *f.calls, *MANIFEST}))}
    names = {n: i for i, n in enumerate(sorted({*f.emitted, *ledger, *f.fatal}))}
    args = [
        _ids(sorted(DEFINED), methods),
        _ids(sorted(case.inert), methods),
        _ids(f.calls, methods),
        _ids(MANIFEST, methods),
        _ids(sorted(f.emitted), names),
        _ids(sorted(ledger), names),
        _ids(f.fatal, names),
    ]
    return f"out(M.audit({', '.join(args)}))"


_OUT = (
    "def out(v: M.Verdict) -> List<U32>:\n  match v:\n"
    "    case M.Verdict{a, b, c, d, e, f, g, h}:\n"
    "      [Bool.to_u32(a), Bool.to_u32(b), Bool.to_u32(c), Bool.to_u32(d), Bool.to_u32(e), "
    "Bool.to_u32(f), Bool.to_u32(g), Bool.to_u32(h)]\n"
)


def _programs(calls: list[str], chunk: int = 8) -> list[str]:
    return [
        cases_program(calls[i : i + chunk], defs=_OUT, returns="List<List<U32>>")
        for i in range(0, len(calls), chunk)
    ]


def _verdict(row: list[int]) -> tuple[bool, ...]:
    a, b, c, d, e, f, g, h = map(bool, row)
    return (a, b, c, d, e, f or g, h)


RAW = (*FIELDS[:5], "unledgered", "unemitted", "fatal_silent")


@pytest.fixture(scope="module")
def raw_side(bend_cases) -> list[dict[str, bool]]:
    """Each case's eight verdict components, one per law."""
    rows = bend_cases("health_check_manifest", _programs([_call(c) for c in CASES]), model=MODEL)
    return [dict(zip(RAW, map(bool, r), strict=True)) for r in rows]


@pytest.fixture(scope="module")
def bend_side(raw_side) -> list[tuple[bool, ...]]:
    return [_verdict(list(r.values())) for r in raw_side]


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_the_live_checker_runs_the_manifest(bend_side) -> None:
    assert CASES[0].label == "clean"
    assert bend_side[0] == (False,) * len(FIELDS), dict(zip(FIELDS, bend_side[0], strict=True))


def test_cases_cover_every_route(raw_side) -> None:
    for name in RAW:
        assert_covers({r[name] for r in raw_side}, {True, False}, name)
    assert len(CASES) >= 20, len(CASES)


#: Each planted violation turns its own law's component red.
PLANTED = {
    "repeat": "twice",
    "drop": "orphaned",
    "swap": "reordered",
    "call unknown": "unknown",
    "run allowlisted": "stale",
    "allowlist outlives method": "stale",
    "rename": "unledgered",
    "unledger": "unledgered",
    "ledger extra": "unemitted",
    "fatal unemitted": "fatal_silent",
    "rename fatal": "fatal_silent",
}


@pytest.mark.parametrize("prefix", sorted(PLANTED))
def test_a_planted_violation_turns_its_law_red(prefix: str, raw_side) -> None:
    rows = [r for c, r in zip(CASES, raw_side, strict=True) if c.label.startswith(prefix)]
    assert rows and all(r[PLANTED[prefix]] for r in rows), (prefix, rows)


def test_the_live_checker_has_one_orchestrator() -> None:
    """The extractor reads run_all_checks; a second caller of check_* would escape it."""
    assert set(MANIFEST) == DEFINED - INERT
    assert len(MANIFEST) == len(set(MANIFEST))


@pytest.mark.parametrize(
    ("old", "new", "fn", "route"),
    [
        (
            "return [n.attr for n in sorted(hits, key=lambda n: (n.lineno, n.col_offset))]",
            "return list(dict.fromkeys(n.attr for n in sorted(hits, key=lambda n: (n.lineno, n.col_offset))))",
            "invoked_check_sequence",
            "repeat",
        ),
        (
            "return [n.attr for n in sorted(hits, key=lambda n: (n.lineno, n.col_offset))]",
            "return sorted(n.attr for n in hits)",
            "invoked_check_sequence",
            "clean",
        ),
        (
            'and node.value.id == "self"\n    ]',
            "and node.value.id == \"self\"\n        and hasattr(__import__('spectramr.infrastructure.validation.config_health_checker', "
            "fromlist=['x']).ConfigHealthChecker, node.attr)\n    ]",
            "invoked_check_sequence",
            "call unknown",
        ),
    ],
    ids=["repeat_deduped", "order_sorted", "unknown_filtered"],
)
def test_planted_extractor_mutation_is_caught(old, new, fn, route, bend_cases) -> None:
    mutant = _plant(orphans, old, new, fn)
    # Only the cases of the route the mutant breaks: each Bend case costs seconds.
    cases = [c for c in CASES if c.label.startswith(route)]
    assert cases, route
    rows = bend_cases(
        "health_check_manifest_mutant", _programs([_call(c, mutant) for c in cases]), model=MODEL
    )
    assert [_verdict(r) for r in rows] != list(map(_python_side, cases))


@pytest.mark.parametrize(
    ("module", "old", "new", "fn", "kw"),
    [
        (
            orphans,
            "defined - invoked - inert, ",
            "defined - invoked, ",
            "orphan_verdict",
            "verdict",
        ),
        (orphans, "inert - (defined - invoked)", "inert & invoked", "orphan_verdict", "verdict"),
        (
            names_gate,
            "        if was == now:\n            continue\n",
            "        continue\n",
            "violations",
            "violations",
        ),
        (
            names_gate,
            "        if n not in all_names\n",
            "        if n in ()\n",
            "violations",
            "violations",
        ),
    ],
    ids=["allowlist_ignored", "gone_allowlist_entry_kept", "ledger_unchecked", "fatal_unchecked"],
)
def test_planted_python_mutation_is_caught(module, old, new, fn, kw, bend_side) -> None:
    mutant = _plant(module, old, new, fn)
    assert caught(lambda c: _python_side(c, **{kw: mutant}), zip(CASES, bend_side, strict=True))
