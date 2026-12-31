"""``solver_positions.seat_plan`` matches the proven model on every combination of its facts.

The fact space is finite, so it is enumerated whole, one unknown domain name each way
included. The installed solvers then go through ``solver_facts``: each must have a seat,
each seat a solver, and each seat must get what the solver's own row says it returns.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from types import FunctionType
from typing import Any

import pytest
from bend_toolchain import (
    BEND_ROOT,
    assert_agrees,
    assert_covers,
    bend_bool,
    cases_program,
    caught,
    plant,
)
from solver_position_mutants import FACTS, PYTHON
from spectramr_io import solvers

from spectramr.infrastructure.physics import solver_positions as sp

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "solver_position" / "model.bend"
POSITIONS = {
    "kspace_fill": "KspaceFill",
    "coil_maps": "CoilMaps",
    "initial_recon": "InitialRecon",
    "input_fit": "InputFit",
    "data_consistency": "DataConsistency",
    "image_step": "ImageStep",
    "output_fit": "OutputFit",
}
READS = {
    "kspace": "ReadsKspace",
    "image": "ReadsImage",
    "coil_images": "ReadsCoilImages",
    "sinogram": "ReadsOther",
}
GIVES = {
    "kspace": "GivesKspace",
    "image": "GivesImage",
    "coil_maps": "GivesMaps",
    "image_and_coils": "GivesImageAndMaps",
    "parameters": "GivesParameters",
    "sinogram": "GivesOther",
}
GRADIENTS = {"not_needed": "NotNeeded", "exact": "Exact", "detached": "Detached"}
REFUSALS = {
    "wrong_domain": "WrongDomain",
    "no_reference": "NoReference",
    "no_slot": "NoSlot",
    "missing_input": "MissingInput",
    "wrong_phase": "WrongPhase",
    "wrong_sampling": "WrongSampling",
    "no_gradient": "NoGradient",
}
#: 10 * gradient + refusal, each numbered from 1 in the order above and 0 when absent.
G = {name: 10 * (k + 1) for k, name in enumerate(GRADIENTS)}
R = {name: k + 1 for k, name in enumerate(REFUSALS)}

FLAGS = [False, True]
OUTER = list(itertools.product(POSITIONS, READS, GIVES, FLAGS, FLAGS))  # ..., reference, linear
#: slot, inputs, phase, sampling, trainable, report-only
ARMS = list(itertools.product(FLAGS, repeat=6))
CASES = [(*o, *a) for o in OUTER for a in ARMS]


def _index(name: str, kind: str, absent: str, ctors: Mapping[str, str], codes: Any) -> str:
    rows = [(absent, 0), *((c, codes[k]) for k, c in ctors.items())]
    body = "".join(f"    case M.{c}{{}}:\n      {n}\n" for c, n in rows)
    return f"def {name}(x: M.{kind}) -> U32:\n  match x:\n{body}\n"


def _defs() -> str:
    calls = ", ".join(
        "code(M.seat_plan(p, r, g, ref, {}, {}, {}, {}, {}, lin, {}))".format(*map(bend_bool, a))
        for a in ARMS
    )
    return (
        _index("grad", "Grad", "NoGradientField", GRADIENTS, G)
        + _index("why", "Why", "NoRefusalField", REFUSALS, R)
        + "def code(q: M.Plan) -> U32:\n  match q:\n"
        "    case M.Plan{g, w}:\n      U32.add(grad(g), why(w))\n\n"
        "def arms(+p: M.Pos, +r: M.In, +g: M.Out, +ref: Bool, +lin: Bool) -> List<U32>:\n"
        f"  [{calls}]\n"
    )


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [
        f"arms(M.{POSITIONS[p]}{{}}, M.{READS[r]}{{}}, M.{GIVES[g]}{{}}, {bend_bool(x)}, {bend_bool(d)})"
        for p, r, g, x, d in OUTER
    ]
    program = cases_program(calls, defs=_defs(), returns="List<List<U32>>")
    return [c for row in bend_cases("solver_position", program, model=MODEL) for c in row]


def _python_side(case: tuple, seat_plan: FunctionType = sp.seat_plan) -> int:
    """``seat_plan`` in the enums of its own module, so that a planted copy reads its own."""
    position, reads, gives, ref, linear, slot, inputs, phase, sampling, trainable, report = case
    ns = seat_plan.__globals__
    plan = seat_plan(
        ns["SolverFacts"](reads=reads, gives=gives, takes_reference=ref, differentiable=linear),
        ns["Position"](position),
        ns["ArmFacts"](
            trainable_upstream=trainable,
            report_only=report,
            has_slot=slot,
            inputs_delivered=inputs,
            phase_kept=phase,
            sampling_fits=sampling,
        ),
    )
    gradient = 0 if plan.gradient is None else G[plan.gradient.value]
    return gradient + (0 if plan.refusal is None else R[plan.refusal.value])


def test_the_case_set_names_every_value_python_knows() -> None:
    """A position, gradient, refusal or served domain added to Python without a case is red."""
    assert set(POSITIONS) == {p.value for p in sp.Position}
    assert set(GRADIENTS) == {g.value for g in sp.Gradient}
    assert list(REFUSALS) == [r.value for r in sp.Refusal]
    assert set(READS) - {"sinogram"} == set().union(*sp._READS.values())
    assert set(GIVES) - {"sinogram"} == set().union(*sp._GIVES.values())


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    """Every outcome occurs, and every seat is both built and refused."""
    assert_covers(bend_side, [*G.values(), *R.values()])
    seen = {(c[0], out > 9) for c, out in zip(CASES, bend_side, strict=True)}
    assert_covers(seen, itertools.product(POSITIONS, FLAGS), "seat")


@pytest.mark.parametrize("name", sorted(PYTHON))
def test_planted_python_mutation_is_caught(name: str, bend_side) -> None:
    mutant = plant(sp, *PYTHON[name], "seat_plan")
    pairs = zip(CASES, bend_side, strict=True)
    assert caught(lambda c: _python_side(c, seat_plan=mutant), pairs, errors=()), name


# ---- the installed solvers ----

ROWS = {name: solvers.solver_meta(name) for name in solvers.list_solvers()}


def _outputs(row: Mapping[str, Any]) -> set[str]:
    return {name for name, _, _ in row["outputs"]}


def _is_image(row: Mapping[str, Any]) -> bool:
    return row["task"] == "reconstruction" and row["output_domain"] in {
        "image",
        "coil_images",
        "image_and_coils",
    }


#: What the solver's own row must say it returns before the seat can use it.
SEAT_GETS: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "kspace_fill": lambda row: row["output_domain"] == "kspace" and "maps" not in _outputs(row),
    "coil_maps": lambda row: "maps" in _outputs(row),
    "initial_recon": _is_image,
    "input_fit": lambda row: row["task"] == "parameter_mapping",
    "data_consistency": lambda row: _is_image(row) and "x_ref" in {*row["required"], *row["optional"]},
    "image_step": _is_image,
    "output_fit": lambda row: row["task"] == "parameter_mapping",
}  # fmt: skip


def _solver_defects(ns: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What is wrong between the rows and the seats ``ns`` (a ``solver_positions``) gives them."""
    out, seen = [], set()
    for name, row in rows.items():
        facts = ns["solver_facts"](row)
        seats = [p.value for p in ns["positions_of"](facts)]
        seen |= set(seats)
        if not seats:
            out.append(f"{name}: ({facts.reads}, {facts.gives}) has no seat")
        out += [f"{name}: {p} cannot use its output" for p in seats if not SEAT_GETS[p](row)]
        # The image itself, not a root sum of squares of it, must be linear in the reference.
        if facts.differentiable and not (
            facts.takes_reference
            and row["linear"]
            and row["output_domain"] == "image"
            and "training" not in row["arrays"]
        ):
            out.append(f"{name}: is not linear in its reference")
    return out + [f"{p}: no installed solver" for p in POSITIONS if p not in seen]


def test_every_installed_solver_has_a_seat_that_can_use_it() -> None:
    assert ROWS and not (bad := _solver_defects(vars(sp), ROWS)), bad


def test_the_installed_solvers_seats_are_the_models(bend_side) -> None:
    """``positions_of`` names the seats the proven model builds in an arm that supplies all."""
    model = dict(zip(CASES, bend_side, strict=True))
    for name, row in ROWS.items():
        f = sp.solver_facts(row)
        facts = (f.reads, f.gives, f.takes_reference, f.differentiable)
        want = [
            p for p in POSITIONS if model[(p, *facts, True, True, True, True, False, False)] > 9
        ]
        assert [p.value for p in sp.positions_of(f)] == want, name


@pytest.mark.parametrize("name", sorted(FACTS))
def test_planted_fact_mutation_is_caught(name: str) -> None:
    mutant = plant(sp, *FACTS[name], "solver_facts").__globals__
    assert _solver_defects(mutant, ROWS), name


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_domain": "image", "output_domain": "kspace"}, "has no seat"),
        ({"input_domain": "sinogram"}, "has no seat"),
        ({"output_domain": "coil_images"}, "is not linear in its reference"),
    ],
)
def test_a_solver_of_a_new_class_is_reported(changes: dict[str, str], message: str) -> None:
    rows = {**ROWS, "planted": {**ROWS["cg_sense"], **changes}}
    assert [d for d in _solver_defects(vars(sp), rows) if d.startswith("planted") and message in d]
