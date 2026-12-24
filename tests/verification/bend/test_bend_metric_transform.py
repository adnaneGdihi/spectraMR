"""The metric transform resolves as the proven Bend model does (``measure/metric_transform``).

The same declarations go through ``resolve_metric_transform(strict=True)`` on every call
shape production uses (training, validation, audit, the fallback validation block, a
mapping, the flat legacy spelling) over a finite space, and through live arms via the
PLAN fact. Names become ids as the model numbers them: 0 for no transform, 1..k for the
registered set, then each unregistered name. The runtime call (``strict=False``) is
checked against the pre-ruling per-path winner on every disagreement.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from types import SimpleNamespace as Ns
from typing import Any

import pytest
from bend_toolchain import BEND_ROOT, REPO, bend_bool, cases_program, run_cases

from spectramr.infrastructure.training.utils import metric_transform as mt
from spectramr.infrastructure.validation.plan_facts import metric_transform as fact_mod
from spectramr.infrastructure.validation.plan_facts.intents import (
    metric_transform_is_the_declared_one as intent,
)
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "measure" / "metric_transform"
TRAIN = (None, " None ", "IFFT_Magnitude", "ifft_sense_adjoint", "fft")
SCORE = (None, "none", "ifft_magnitude", "ifft_sense_adjoint", "fft")
CALLER = (None, "SENSE_Magnitude", "fft")
DOMAINS = ((None, None), ("NONE", None), (None, " none"), ("image", "image"))
SHAPES = ("training", "validation", "audit", "fallback", "mapping", "flat")
LIVE_SAMPLE = 40
NAMED_ARMS = (
    "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml",
    "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0_mask_random.yaml",
    "experiments/inprogress/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
    "experiments/inprogress/n2n/n2n_b_rep_pair_m4raw.yaml",
    # Outside inprogress and still disagreeing: the live Disagreed route.
    "experiments/active/experiment_11a_swin_diff_rec_fourier.yaml",
    "experiments/active/experiment_114_mamba.yaml",
)

#: shape, metrics.transform, output_transform, caller, metrics.domain, scoring.domain
Case = tuple[str, Any, Any, Any, Any, Any]


def _call(case: Case) -> tuple[tuple, dict]:
    """The resolver's arguments for one case, laid out as that call shape lays them out."""
    shape, t, s, c, md, sd = case
    metrics = Ns(transform=t, domain=md)
    validation = Ns(scoring=Ns(output_transform=s, domain=sd))
    kw: dict[str, Any] = {"caller_override": c}
    if shape == "training":
        return (metrics, metrics), {**kw, "fallback_validation_config": validation}
    if shape == "validation":
        return (validation, metrics), {**kw, "fallback_validation_config": validation}
    if shape == "audit":
        return (validation, metrics), kw
    if shape == "fallback":
        return (Ns(scoring=Ns(domain=sd)), metrics), {
            **kw,
            "fallback_validation_config": validation,
        }
    if shape == "mapping":
        first = {"scoring": {"output_transform": s, "domain": sd}}
        return (first, {"transform": t, "domain": md}), kw
    return (Ns(output_transform=s, domain=sd, scoring=None), metrics), kw


def _python(case: Case) -> tuple:
    args, kw = _call(case)
    return fact_mod.outcome_of(lambda: mt.resolve_metric_transform(*args, **kw, strict=True))


def _suppressed(md: Any, sd: Any) -> bool:
    return any(v is not None and str(v).strip().lower() == "none" for v in (md, sd))


def _space() -> list[Case]:
    return [
        (shape, t, s, c, md, sd)
        for shape, t, s, c, (md, sd) in itertools.product(SHAPES, TRAIN, SCORE, CALLER, DOMAINS)
    ]


Inputs = tuple[bool, Any, Any, Any]  # suppressed, caller, train, score (raw)


def _bend(inputs: list[Inputs], run_bend, work: Path) -> list[tuple]:
    implemented = tuple(sorted(mt.IMPLEMENTED_METRIC_TRANSFORMS))
    of = intent.numbering(implemented)
    d, k = of(mt.scoring_default()), len(implemented)
    calls = [
        f"out(M.resolve({bend_bool(sup)}, {intent.maybe(of, c)}, "
        f"{intent.maybe(of, t)}, {intent.maybe(of, s)}, {d}, {k}))"
        for sup, c, t, s in inputs
    ]
    tags = ("Suppressed", "ByCaller", "Declared", "Default", "Disagreed", "Unknown")
    rows = [
        f"    case M.{tag}{{+n}}:\n      [{i}, n]"
        if tag in ("ByCaller", "Declared", "Default")
        else f"    case M.{tag}{{}}:\n      [{i}]"
        for i, tag in enumerate(tags)
    ]
    defs = "def out(r: M.Out) -> List<U32>:\n  match r:\n" + "\n".join(rows) + "\n"
    text = cases_program(calls, defs=defs, returns="List<List<U32>>")
    raw = run_cases(run_bend, work, text, model=LAW_DIR / "model.bend")
    names = {of(x): x for x in (None, *implemented)}
    kinds = ("suppressed", "caller", "declared", "default", "disagreed", "unknown")
    return [(kinds[r[0]], names.get(r[1]) if len(r) > 1 else None) for r in raw]


def _live_arms() -> list[str]:
    arms = sorted(
        str(p.relative_to(REPO))
        for p in tracked_yamls(REPO / "experiments" / "inprogress")
        if "transform:" in p.read_text(errors="ignore")
    )
    return sorted({*random.Random(0).sample(arms, min(LIVE_SAMPLE, len(arms))), *NAMED_ARMS})


@pytest.fixture(scope="module")
def live() -> list[tuple[str, Any]]:
    from spectramr.config.settings import TrainingSettings

    rows = []
    for arm in _live_arms():
        try:
            settings = TrainingSettings.from_yaml(REPO / arm)
        except Exception:  # an unloadable arm scores nothing; the audit owns it
            continue
        f = fact_mod.metric_transform_fact(settings)
        if f is not None and not f.errors:
            rows.append((arm, f))
    return rows


@pytest.fixture(scope="module")
def cases(live) -> tuple[list[Inputs], list[tuple]]:
    space = _space()
    inputs = [(_suppressed(md, sd), c, t, s) for _, t, s, c, md, sd in space]
    inputs += [(f.suppressed, None, f.training, f.scoring) for _, f in live]
    return inputs, [_python(c) for c in space] + [f.outcome for _, f in live]


@pytest.fixture(scope="module")
def bend_side(cases, run_bend, tmp_path_factory) -> list[tuple]:
    return _bend(cases[0], run_bend, tmp_path_factory.mktemp("metric_transform"))


def test_python_matches_the_proven_model(cases, bend_side) -> None:
    bad = [(i, p, b) for i, p, b in zip(*cases, bend_side, strict=True) if p != b]
    assert not bad, bad[:5]


@pytest.mark.parametrize(
    ("spelling", "name"),
    [
        (None, None),
        ("none", None),
        (" None ", None),
        ("", None),
        ("null", None),
        ("IFFT_Magnitude", "ifft_magnitude"),
        ("fft", "fft"),
    ],
)
def test_spellings_canonicalise_as_the_model_numbers_them(spelling, name) -> None:
    """Stated here, not read from production: the ids above come from this same function."""
    assert mt.canonical_metric_transform(spelling) == name


def _route(inp: Inputs) -> str:
    sup, c, t, s = inp
    name = mt.canonical_metric_transform
    scored = mt.scoring_default() if s is None else name(s)
    if t is not None and name(t) != scored:
        return "disagree_both" if s is not None else "disagree_alone"
    if sup:
        return "suppressed"
    if c is not None:
        return "caller"
    return "declared" if s is not None else "default"


def test_cases_cover_every_route_with_both_outcomes(cases, live) -> None:
    routes = {(_route(i), p[0]) for i, p in zip(*cases, strict=True)}
    assert {r for r, _ in routes} == {
        "disagree_both",
        "disagree_alone",
        "suppressed",
        "caller",
        "declared",
        "default",
    }
    for route in ("caller", "declared"):
        assert {(route, "unknown"), (route, route)} <= routes
    assert {("default", "default"), ("disagree_both", "disagreed")} <= routes
    live_kinds = {f.outcome[0] for _, f in live}
    assert {"declared", "disagreed"} <= live_kinds and len(live) >= 20


def _legacy(case: Case) -> str | None:
    """The pre-ruling winner on a disagreement: the first slot's flat transform, else the scoring."""
    shape, t, s, c, md, sd = case
    if _suppressed(md, sd):
        return None
    raw = c if c is not None else t if shape == "training" else s
    return mt.canonical_metric_transform(raw)


def test_the_runtime_keeps_each_paths_winner_on_a_disagreement(caplog) -> None:
    mt._WARNED.clear()
    conflicts = [c for c in _space() if _python(c)[0] == "disagreed"]
    with caplog.at_level("WARNING"):
        got = [mt.resolve_metric_transform(*a, **kw) for a, kw in map(_call, conflicts)]
    assert [r.name for r in got] == [_legacy(c) for c in conflicts]
    assert [r.suppressed for r in got] == [_suppressed(*c[4:]) for c in conflicts]
    warned = [r.message for r in caplog.records if "audit refuses" in r.message]
    expected = {mt.metric_transform_disagreement(c[1], c[2]) for c in conflicts}
    assert len(warned) == len(set(warned)) == len(expected)
    assert all("metrics.transform=" in w and "output_transform" in w for w in warned)
    assert any("is undeclared, so validation scores under None" in w for w in warned)
    assert any("output_transform is 'ifft_magnitude'" in w for w in warned)


_DISAGREE = mt.metric_transform_disagreement
_RESOLVE = mt.resolve_metric_transform


def _resolve_without(key: str):
    def wrap(*a: Any, **kw: Any) -> Any:
        return _RESOLVE(*a, **{**kw, key: None})

    return wrap


# One Python mutant per route of resolve_metric_transform; each keeps every other route.
_MUTANTS: dict[str, tuple[str, Any]] = {
    "scoring_wins_disagreement": (
        "metric_transform_disagreement",
        lambda t, sc: None if sc is not None else _DISAGREE(t, sc),
    ),
    "lone_training_admitted": (
        "metric_transform_disagreement",
        lambda t, sc: None if sc is None else _DISAGREE(t, sc),
    ),
    "agreement_refused": (
        "metric_transform_disagreement",
        lambda t, sc: _DISAGREE(t, sc) or ("agreed" if t is not None and sc is not None else None),
    ),
    "default_hard_coded": ("scoring_default", lambda: "magnitude"),
    "suppression_ignored": ("_is_suppressed", lambda *a: False),
    "unknown_runs": (
        "IMPLEMENTED_METRIC_TRANSFORMS",
        frozenset({*mt.IMPLEMENTED_METRIC_TRANSFORMS, "fft"}),
    ),
    "caller_ignored": ("resolve_metric_transform", _resolve_without("caller_override")),
    "fallback_ignored": (
        "resolve_metric_transform",
        _resolve_without("fallback_validation_config"),
    ),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, cases, bend_side, monkeypatch) -> None:
    monkeypatch.setattr(mt, *_MUTANTS[name])
    got = [_python(c) for c in _space()]
    assert got != bend_side[: len(got)], name
