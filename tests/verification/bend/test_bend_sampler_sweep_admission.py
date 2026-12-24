"""``sampler_sweep_admission`` and its grid rows match the proven sweep-admission model.

The test classifies each argument itself: a grid is a tuple of at most three values drawn
from nan, inf, -inf, 0.5, 1, 1.5 and 2 (the model's five value classes), the axis is nfe,
cfg or an unknown name, and max_nfe is None, 1 or 2. Three layered products cover
every grid under every axis with the facts all favourable, every fact combination on
each admitted grid, and every fact combination on two refused grids. A verdict is
compared as (admitted, REASONS key).
"""

from __future__ import annotations

import inspect
import itertools
import math
from types import SimpleNamespace as Ns

import pytest
import sampler_sweep_mutants as mutants
from bend_toolchain import BEND_ROOT, bend_bool, cases_program, caught, mismatches, plant

from spectramr.config.schemas import sampler_sweep as grid_mod
from spectramr.infrastructure.training import sampler_sweep_admission as adm
from spectramr.infrastructure.training.sampler_sweep import SweepFacts

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "sampler_sweep_admission" / "model.bend"

AXES = [*grid_mod.SWEEP_AXES, "temperature"]
FLOATS = [math.nan, math.inf, -math.inf, 0.5, 1.0, 1.5, 2.0]
GRIDS = [g for n in range(4) for g in itertools.product(FLOATS, repeat=n)]
BOOL = [False, True]
# (test_set_declared, calibration_owns_test, field_guided, guidance_trained, step_consumer,
#  max_nfe, deterministic)
FACTS = list(itertools.product(BOOL, BOOL, BOOL, BOOL, [None, "ddim"], [None, 1, 2], BOOL))
FAVOURABLE = (True, False, True, True, "ddim", None, True)
_ADMITTED_GRIDS = [
    (ax, g)
    for ax in grid_mod.SWEEP_AXES
    for g in GRIDS
    if grid_mod.sweep_grid_refusal(ax, g) is None
]
CASES = list(
    dict.fromkeys(
        [(ax, g, *FAVOURABLE) for ax in AXES for g in GRIDS]
        + [(ax, g, *f) for ax, g in _ADMITTED_GRIDS for f in FACTS]
        + [(ax, g, *f) for ax in grid_mod.SWEEP_AXES for g in [(), (0.5,)] for f in FACTS]
    )
)
CHUNK = 2500

# The model's Why constructors, in declaration order, with the REASONS key each stands for.
WHY = [
    ("Clear", None),
    ("UnknownAxis", "unknown_axis"),
    ("EmptyGrid", "empty_grid"),
    ("NonFinite", "non_finite"),
    ("BelowOne", "below_one"),
    ("Duplicate", "duplicate"),
    ("NotIncreasing", "not_increasing"),
    ("NfeNotInteger", "nfe_not_integer"),
    ("NoTestSet", "no_test_set"),
    ("CalibrationOwnsTest", "calibration_owns_test"),
    ("CfgNotFieldGuided", "cfg_not_field_guided"),
    ("CfgNullPathUntrained", "cfg_null_path_untrained"),
    ("NoStepParameter", "no_step_parameter"),
    ("NfeAboveHorizon", "nfe_above_horizon"),
    ("Nondeterministic", "nondeterministic"),
]
KEY_INDEX = {key: i for i, (_, key) in enumerate(WHY)}
VAL = {0.5: "M.Half{}", 1.0: "M.One{}", 1.5: "M.OneHalf{}", 2.0: "M.Two{}"}
AXIS = {"nfe": "M.Nfe{}", "cfg": "M.Cfg{}"}
HORIZON = {None: "M.HNone{}", 1: "M.H1{}", 2: "M.H2{}"}


def _code(verdict) -> int:
    assert verdict.reason == (None if verdict.key is None else adm.REASONS[verdict.key])
    return int(verdict.admitted) + 2 * KEY_INDEX[verdict.key]


_b = bend_bool


def _grid(g) -> str:
    vals = [VAL.get(v, "M.NonFin{}") if math.isfinite(v) else "M.NonFin{}" for v in g]
    return f"M.G{len(g)}{{{', '.join(vals)}}}" if vals else "M.G0{}"


def _bend_call(case) -> str:
    ax, g, test, cal, fg, gt, sc, ts, det = case
    flags = ", ".join(map(_b, (test, cal, fg, gt, sc is not None)))
    return (
        f"out(M.decide({AXIS.get(ax, 'M.AxOther{}')}, {_grid(g)}, {flags}, "
        f"{HORIZON[ts]}, {_b(det)}))"
    )


def _bend_program(cases) -> str:
    whys = "".join(f"    case M.{name}{{}}:\n      {i}\n" for i, (name, _) in enumerate(WHY))
    defs = (
        f"def why_index(w: M.Why) -> U32:\n  match w:\n{whys}\n"
        "def flag(b: Bool) -> U32:\n  match b:\n"
        "    case True{}:\n      1\n    case False{}:\n      0\n\n"
        "def out(a: M.Adm) -> U32:\n  match a:\n    case M.Adm{+o, +w}:\n"
        "      U32.add(flag(o), U32.mul(2, why_index(w)))\n"
    )
    return cases_program(map(_bend_call, cases), defs=defs)


def _python_side(case, decide=adm.sampler_sweep_admission) -> int:
    ax, g, test, cal, fg, gt, sc, ts, det = case
    return _code(
        decide(
            axis=ax,
            values=g,
            test_set_declared=test,
            calibration_owns_test=cal,
            field_guided=fg,
            guidance_trained=gt,
            step_consumer=sc,
            max_nfe=ts,
            deterministic=det,
        )
    )


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[tuple, int]:
    chunks = (_bend_program(CASES[i : i + CHUNK]) for i in range(0, len(CASES), CHUNK))
    codes = bend_cases("sampler_sweep_admission", chunks, model=MODEL)
    return dict(zip(CASES, codes, strict=True))


def test_the_model_names_every_reason() -> None:
    assert {key for _, key in WHY} - {None} == set(adm.REASONS)
    assert set(grid_mod.GRID_REASONS) <= set(adm.REASONS)


def test_python_matches_the_proven_model(bend_side) -> None:
    bad = mismatches(bend_side, _python_side, bend_side.values())
    assert not bad, (len(bad), bad[:5])


def test_cases_cover_every_route(bend_side) -> None:
    hit = {code // 2 for code in bend_side.values()}
    assert hit == set(range(len(WHY))), sorted(set(range(len(WHY))) - hit)
    for axis in grid_mod.SWEEP_AXES:
        assert {bend_side[c] % 2 for c in CASES if c[0] == axis} == {0, 1}, axis


def _run(case) -> tuple[Ns, Ns]:
    ax, g, test, cal, fg, gt, sc, ts, det = case
    config = Ns(
        validation=Ns(sampling=Ns(sweep=Ns(axis=ax, values=list(g)))),
        data=Ns(
            source=Ns(test_index_path="test.json" if test else None, paired_manifest_path=None)
        ),
    )
    facts = SweepFacts(
        step_consumer=sc, deterministic=det, field_guided=fg, guidance_trained=gt, max_nfe=ts
    )
    return config, Ns(sampler_sweep_facts=lambda: facts, calibration_needs_test_loader=cal)


def _adapter_side(case, admission=adm.sweep_admission_from_run) -> int:
    return _code(admission(*_run(case)))


def test_the_run_adapter_matches_the_proven_model(bend_side) -> None:
    bad = [c for c in CASES if _adapter_side(c) != bend_side[c]]
    assert not bad, (len(bad), bad[:5])
    assert adm.sweep_admission_from_run(Ns(validation=Ns(sampling=Ns(sweep=None))), Ns()) is None


def _decision_with(module, old: str, new: str, name: str):
    """``name`` from the admission module, with ``old`` replaced once in ``module``'s source."""
    if module is adm:
        return plant(adm, old, new, name)
    host = {"__name__": adm.__name__, "__package__": adm.__package__}
    exec(compile(inspect.getsource(adm), adm.__file__, "exec"), host)
    host["sweep_grid_refusal"] = plant(module, old, new, "sweep_grid_refusal")
    return host[name]


@pytest.mark.parametrize(
    ("module", "name"),
    [(grid_mod, n) for n in sorted(mutants.GRID)] + [(adm, n) for n in sorted(mutants.DECISION)],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_planted_python_mutation_is_caught(module, name, bend_side) -> None:
    table = mutants.GRID if module is grid_mod else mutants.DECISION
    mutant = _decision_with(module, *table[name], "sampler_sweep_admission")
    assert caught(_python_side, bend_side.items(), decide=mutant), name


@pytest.mark.parametrize("name", sorted(mutants.ADAPTER))
def test_planted_adapter_mutation_is_caught(name, bend_side) -> None:
    mutant = _decision_with(adm, *mutants.ADAPTER[name], "sweep_admission_from_run")
    assert caught(_adapter_side, bend_side.items(), errors=(), admission=mutant), name
