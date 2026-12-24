"""Every discrete sampling fact resolves as the proven Bend model does.

One law set (``verification/bend/construct/undersampling_resolution``) proves the rule
``resolve_sampling_field`` applies to each sampling fact. Here the same inputs go through
``resolve_undersampling_kwargs`` end to end (schema object and mapping blocks, declared
and undeclared, on each surface), through the rule alone over the whole finite space of
each fact, and through live k-space arms via the PLAN fact extractor. Values become ids
by Python equality, so ``True == 1`` and a str-enum equal to its value share an id.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any

import pytest
from bend_toolchain import BEND_ROOT, REPO, cases_program, run_cases

from spectramr.models.diffusion import kspace_process as kp
from tests.utils.corpus import tracked_yamls

surf = kp.sampling_surfaces

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "construct" / "undersampling_resolution"
BUILT, OMITTED, REFUSED = "built", "omitted", "refused"
#: Three distinct declarable values per fact (two for a boolean or an axis).
VALUES: dict[str, tuple[Any, ...]] = {
    "mask_type": ("density_nested", "random", "cartesian_vd"),
    "schedule_type": ("step", "power_law", "linear"),
    "mask_direction": ("phase", "readout", "y"),
    "enforce_nested": (True, False),
    "phase_encode_axis": (-1, -2),
}
LIVE_SAMPLE = 40
NAMED_ARMS = (
    "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml",
    "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0_mask_random.yaml",
    "experiments/inprogress/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
)

Surface = tuple[str, Any, Any, Any, Any]  # key, block, kwargs, block value, literal
#: The YAML spellings, stated here rather than read from SAMPLING_FIELDS, so a wrong entry
#: in production's table cannot move the cases and the resolver together.
SPELLING: dict[str, tuple[str | None, str]] = {
    "mask_type": ("acceleration_type", "acceleration_type"),
    "schedule_type": ("schedule_type", "schedule_type"),
    "mask_direction": ("mask_direction", "mask_direction"),
    "enforce_nested": ("enforce_nested", "enforce_nested"),
    "phase_encode_axis": (None, "phase_encode_axis"),
}


def _literal(key: str) -> Any:
    return None if key == "phase_encode_axis" else surf.SAMPLING_FIELDS[key][2]


def _rule(surface: Surface) -> tuple:
    """The rule alone, read from the module so a monkeypatched mutant is what runs."""
    _, a, o, s, lit = surface
    try:
        v = surf.resolve_sampling_field(a, o, s, lit, conflict="{block!r} vs {kwargs!r}")
    except ValueError:
        return (REFUSED,)
    return (OMITTED,) if v is None else (BUILT, v)


def _pure_cases() -> list[Surface]:
    out = []
    for key, vals in VALUES.items():
        space = (None, *vals)
        out += [(key, a, o, s, _literal(key)) for a, o, s in itertools.product(space, repeat=3)]
    return out


def _block(key: str, a: Any, as_schema: bool) -> Any:
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    field = SPELLING[key][0]
    declared = {} if a == "<undeclared>" or field is None else {field: a}
    if not as_schema:
        return declared
    try:
        return AccelerationConfigSchema(**declared)
    except ValueError:  # the schema refuses the value before the resolver sees it
        return None


def _e2e() -> list[tuple[tuple[Any, dict, Any, str], Any, Any]]:
    """``((block, kwargs, axis argument, key), block declares, kwargs declares)``, per fact."""
    out = []
    for key, vals in VALUES.items():
        mine = ("<undeclared>", None, *vals)
        theirs = ("<absent>", None, *vals)
        over_key = SPELLING[key][1]
        for a, o, as_schema in itertools.product(mine, theirs, (True, False)):
            over = {} if o == "<absent>" else {over_key: o}
            if key == "phase_encode_axis":
                axis = None if a == "<undeclared>" else a
                block = _block(key, "<undeclared>", as_schema)
            else:
                # phase/readout resolve through a declared axis; C4 does not model that.
                axis, block = -1, _block(key, a, as_schema)
            if block is not None:
                declared = (None if a == "<undeclared>" else a, None if o == "<absent>" else o)
                out.append(((block, over, axis, key), *declared))
    return out


def _e2e_cases() -> list[tuple[Any, dict, Any, str]]:
    return [case for case, _, _ in _e2e()]


def _resolved(block: Any, over: dict, axis: Any, key: str, strict: bool = True) -> tuple:
    """End to end; ``strict`` asserts a refusal is this law set's (a mutant may raise elsewhere)."""
    try:
        r = kp.resolve_undersampling_kwargs(block, over, phase_encode_axis=axis)
    except ValueError as exc:
        assert not strict or "sampling fact" in str(exc) or "declared twice" in str(exc), exc
        return (REFUSED,)
    return (OMITTED,) if r.get(key) is None else (BUILT, r[key])


def _surface(block: Any, over: dict, axis: Any, key: str) -> Surface:
    from spectramr.infrastructure.validation.plan_facts.undersampling import read_surfaces

    return next(s for s in read_surfaces(block, over, axis) if s[0] == key)


class _Ids:
    """Ids by Python equality within one fact, the comparison the resolver makes."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, Any]] = []

    def __call__(self, key: str, v: Any) -> int:
        for n, (k, w) in enumerate(self.seen):
            if k == key and w == v:
                return n
        self.seen.append((key, v))
        return len(self.seen) - 1


def _bend_outcomes(surfaces: list[Surface], run_bend, work: Path) -> list[tuple]:
    ids = _Ids()

    def m(key: str, v: Any) -> str:
        return "None{}" if v is None else f"Some{{{ids(key, v)}}}"

    calls = [
        f"out(M.resolve_field({m(k, a)}, {m(k, o)}, {m(k, s)}, {m(k, lit)}))"
        for k, a, o, s, lit in surfaces
    ]
    defs = (
        "def out(r: M.Out) -> List<U32>:\n  match r:\n    case M.Built{+v}:\n      [0, v]\n"
        "    case M.Omitted{}:\n      [1]\n    case M.Refused{}:\n      [2]\n"
    )
    text = cases_program(calls, defs=defs, returns="List<List<U32>>")
    raw = run_cases(run_bend, work, text, model=LAW_DIR / "model.bend")
    tags = {1: (OMITTED,), 2: (REFUSED,)}
    return [(BUILT, ids.seen[r[1]][1]) if r[0] == 0 else tags[r[0]] for r in raw]


def _live_arms() -> list[str]:
    arms = sorted(
        str(p.relative_to(REPO))
        for p in tracked_yamls(REPO / "experiments" / "inprogress")
        if "kspace_cold_diffusion" in p.read_text(errors="ignore")
    )
    return sorted({*random.Random(0).sample(arms, min(LIVE_SAMPLE, len(arms))), *NAMED_ARMS})


@pytest.fixture(scope="module")
def live() -> list[tuple[str, Surface, tuple]]:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts.undersampling import undersampling_fact

    rows = []
    for arm in _live_arms():
        try:
            settings = TrainingSettings.from_yaml(REPO / arm)
        except Exception:  # an unloadable arm builds nothing; the audit owns it
            continue
        fact = undersampling_fact(settings)
        if fact is None or not fact.surfaces:
            continue
        for surface in fact.surfaces:
            if fact.built is None:  # only the facts that disagree are this law set's refusal
                if _route(surface) == "disagree":
                    rows.append((arm, surface, (REFUSED,)))
            else:
                v = dict(fact.built)[surface[0]]
                rows.append((arm, surface, (OMITTED,) if v is None else (BUILT, v)))
    return rows


@pytest.fixture(scope="module")
def cases(live) -> tuple[list[Surface], list[tuple]]:
    """Every surface with the Python outcome: the rule alone, end to end, live arms."""
    pure = _pure_cases()
    e2e = _e2e_cases()
    surfaces = pure + [_surface(*c) for c in e2e] + [s for _, s, _ in live]
    python = [_rule(s) for s in pure] + [_resolved(*c) for c in e2e] + [p for *_, p in live]
    return surfaces, python


@pytest.fixture(scope="module")
def bend_side(cases, run_bend, tmp_path_factory) -> list[tuple]:
    return _bend_outcomes(cases[0], run_bend, tmp_path_factory.mktemp("undersampling"))


def _route(s: Surface) -> str:
    _, a, o, sv, lit = s
    if a is not None and o is not None:
        return "agree" if a == o else "disagree"
    if a is not None or o is not None:
        return "block" if a is not None else "kwargs"
    return "block_value" if sv is not None else ("literal" if lit is not None else "omitted")


def test_python_matches_the_proven_model(cases, bend_side) -> None:
    surfaces, python = cases
    bad = [(s, p, b) for s, p, b in zip(surfaces, python, bend_side, strict=True) if p != b]
    assert not bad, bad[:5]


def test_cases_cover_every_route(cases, live) -> None:
    routes = {_route(s) for s in cases[0]}
    assert routes == {"agree", "disagree", "block", "kwargs", "block_value", "literal", "omitted"}
    e2e = {_route(_surface(*c)) for c in _e2e_cases()}
    assert e2e >= {"agree", "disagree", "block", "kwargs", "block_value", "literal", "omitted"}
    assert {s[0] for _, s, _ in live} == {*VALUES} and len({a for a, *_ in live}) >= 20


def _misread() -> list:
    """Cases whose production-read surfaces differ from what the case declared."""
    return [(c[3], a, o, _surface(*c)[1:3]) for c, a, o in _e2e() if _surface(*c)[1:3] != (a, o)]


def test_production_reads_each_surface_the_case_declared() -> None:
    assert not _misread(), _misread()[:5]


def test_a_misspelled_surface_in_the_field_table_is_caught(monkeypatch) -> None:
    fields = dict(surf.SAMPLING_FIELDS)
    fields["schedule_type"] = ("acceleration_schedule", "schedule_type", "power_law")
    monkeypatch.setattr(surf, "SAMPLING_FIELDS", fields)
    assert {key for key, *_ in _misread()} == {"schedule_type"}


def _first(*vs: Any) -> Any:
    return next((v for v in vs if v is not None), None)


def _refusing(pick, *, when=lambda a, o, s, d: a is not None and o is not None and a != o):
    """A mutant of the rule: ``pick`` chooses the value, ``when`` says when it refuses."""

    def rule(a: Any, o: Any, s: Any, d: Any, *, conflict: str) -> Any:
        if when(a, o, s, d):
            raise ValueError(conflict.format(block=a, kwargs=o))
        return pick(a, o, s, d)

    return rule


# One Python mutant per route of resolve_sampling_field; each keeps every other route.
_MUTANTS = {
    "block_wins_disagreement": _refusing(_first, when=lambda *_: False),
    "kwargs_win_disagreement": _refusing(
        lambda a, o, s, d: _first(o, a, s, d), when=lambda *_: False
    ),
    "agreement_refused": _refusing(_first, when=lambda a, o, s, d: a is not None and o is not None),
    "kwargs_declaration_ignored": _refusing(lambda a, o, s, d: _first(a, s, d)),
    "block_declaration_falls_to_default": _refusing(lambda a, o, s, d: _first(o, s, d)),
    "literal_skips_block_value": _refusing(lambda a, o, s, d: _first(a, o, d, s)),
    "omitted_key_refused": _refusing(
        _first,
        when=lambda a, o, s, d: (
            (a is not None and o is not None and a != o) or _first(a, o, s, d) is None
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, cases, bend_side, monkeypatch) -> None:
    mutant, calls = _MUTANTS[name], []
    monkeypatch.setattr(
        surf, "resolve_sampling_field", lambda *a, **k: (calls.append(1), mutant(*a, **k))[1]
    )
    got = [_rule(s) for s in _pure_cases()] + [_resolved(*c, strict=False) for c in _e2e_cases()]
    assert calls, "the planted rule was never reached"
    assert got != bend_side[: len(got)], name
