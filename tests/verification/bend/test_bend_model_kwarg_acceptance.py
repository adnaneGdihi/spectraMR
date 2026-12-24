"""A model_kwargs key or child param is accepted, unverified or refused as the Bend model says.

One law set (``verification/bend/construct/model_kwarg_acceptance``) proves the step-5 rule:
accepted iff the target's schema declares it, after relocation, otherwise refused naming
the owner or the new home, with the snapshot-only carve-out. Here the same facts, read from
live code, go through the Bend model and through the live judge (``judge_model_kwargs``)
and snapshot lift (``relocate_snapshot_model_kwargs``): the named routes on both surfaces
and every key of every loadable inprogress arm on the authored one. Each planted Python
mutant must disagree with the model. The Bend-free half is
test_model_kwarg_acceptance_cases.py.
"""

from __future__ import annotations

import model_kwarg_acceptance_cases as cases
import model_kwarg_acceptance_harness as h
import model_kwarg_acceptance_mutants as mutants
import pytest
from bend_toolchain import BEND_ROOT, cases_program
from model_kwarg_acceptance_harness import EVERY_ROUTE
from model_kwarg_acceptance_mutants import apply_python_mutant

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "construct" / "model_kwarg_acceptance"
_CHUNK = 500


def _out_def() -> str:
    lines = ["def out(o: M.Out) -> U32:", "  match o:"]
    for name in ("Accepted", "Unverified", "Kept", "Raised"):
        lines += [f"    case M.{name}{{}}:", f"      {h.CODE[f'M.{name}{{}}']}"]
    lines += ["    case M.Refused{+w}:", "      match w:"]
    for who in ("NewHome", "OwnerBlock", "TargetSchema", "ParentSlot"):
        lines += [f"        case M.{who}{{}}:", f"          {h.CODE[f'M.Refused{{M.{who}{{}}}}']}"]
    for name in ("Lifted", "Dropped"):
        lines += [f"    case M.{name}{{+b}}:", "      match b:"]
        for flag in ("True", "False"):
            lines += [f"        case {flag}{{}}:", f"          {h.CODE[f'M.{name}{{{flag}{{}}}}']}"]
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def named() -> list[h.Case]:
    return cases.named_cases()


@pytest.fixture(scope="module")
def bend_side(named, bend_cases) -> dict[str, int]:
    calls = sorted({c.call for c in [*named, *cases.live_cases()]})
    chunks = [calls[i : i + _CHUNK] for i in range(0, len(calls), _CHUNK)]
    programs = [cases_program([f"out({c})" for c in part], defs=_out_def()) for part in chunks]
    codes = bend_cases("model_kwarg_acceptance", programs, model=LAW_DIR / "model.bend")
    return dict(zip(calls, codes, strict=True))


def _disagreements(rows: list[h.Case], bend_side: dict[str, int]) -> list[h.Case]:
    return [c for c in rows if bend_side[c.call] != c.python]


def test_python_matches_the_proven_model(named, bend_side) -> None:
    bad = _disagreements([*named, *cases.live_cases()], bend_side)
    assert not bad, bad[:5]


def test_cases_cover_every_route(named, bend_side) -> None:
    missing = EVERY_ROUTE - {bend_side[c.call] for c in named}
    assert not missing, [h.OUT[m] for m in sorted(missing)]


@pytest.mark.parametrize("name", sorted(mutants.PYTHON))
def test_planted_python_mutation_is_caught(name, named, bend_side, monkeypatch) -> None:
    apply_python_mutant(monkeypatch, name)
    try:
        mutated = cases.named_cases()
    except Exception:  # a mutant that crashes the judge disagrees
        return
    assert _disagreements(mutated, bend_side), name
