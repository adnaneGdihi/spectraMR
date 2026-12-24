"""The acquired-line budget decides as the proven model of ``construct/acquired_budget``.

The cohort's ladders (35, 31, 29 and 24 line rungs, 28 grid rungs over 65,536 bins), built
from their arms, at 195, 198 and 256 acquired lines (times 256 bins on the grid), plus seeded
ladders. Rung lines are compared on the line ladders.
"""

from __future__ import annotations

import logging
import random
from functools import cache

import pytest
import torch
import yaml
from bend_toolchain import (
    BEND_ROOT,
    REPO,
    assert_agrees,
    assert_covers,
    bend_bool,
    cases_program,
    caught,
)

from spectramr.infrastructure.physics.sampling.native_spec import masks as alb
from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    build_process_from_config,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "acquired_budget" / "model.bend"
ARMS = {
    35: "experiments/inprogress/kspace_filling/ablations/experiment_11_boundary_log_kspace.yaml",
    31: "experiments/inprogress/kspace_filling/ablations/reverse/experiment_11_reverse_additive_normalized_even_ladder.yaml",
    29: "experiments/inprogress/exp_11_variant/exp11v_11a_swin_diff_rec.yaml",
    28: "experiments/inprogress/coil_processing/exp_coil_chain_off.yaml",
    24: "experiments/inprogress/kspace_filling/experiment_cross_contrast_kspace_diffusion.yaml",
}
PLANE = (256, 256)
ACQUIRED = (195, 198, 256)
_DEFS = """def nats(+xs: +List<Nat>) -> List<U32>:
  match xs:
    case Nil{}:
      []
    case Con{+x, +t}:
      U32.from_nat(x) <> nats(t)

def flags(+xs: +List<Bool>) -> List<U32>:
  match xs:
    case Nil{}:
      []
    case Con{+x, +t}:
      match x:
        case True{}:
          1 <> flags(t)
        case False{}:
          0 <> flags(t)

def bit(b: Bool) -> List<U32>:
  match b:
    case True{}:
      [1]
    case False{}:
      [0]
"""


@cache
def cohort() -> dict[int, dict]:
    """Each cohort ladder's facts, read off the process its arm builds."""
    logging.disable(logging.WARNING)
    out = {}
    try:
        for k, arm in ARMS.items():
            process = build_process_from_config(yaml.safe_load((REPO / arm).read_text()))
            ranking = process._line_ranking(PLANE)
            core = process._budget_core(ranking, PLANE)[0].reshape(-1)
            scale = ranking.num_lines // PLANE[1]
            out[k] = {
                "process": process,
                "ranking": ranking,
                "kept": ranking.kept.tolist(),
                "core": core,
                "n": ranking.num_lines,
                "strict": ranking.strict,
                "scale": scale,
            }
    finally:
        logging.disable(logging.NOTSET)
    return out


def _u32s(xs) -> str:
    return "[" + ", ".join(str(int(x)) for x in xs) + "]"


def _synthetic(seed: int = 4088) -> list[tuple]:
    rng = random.Random(seed)
    cases = [
        ((32,), 10, 128, False),
        ((96,), 12, 128, False),
        ((3,), 7, 6, False),
        ((5,), 1, 2, False),
        ((128, 128, 64), 195, 256, True),
    ]
    for _ in range(100):
        n = rng.choice([7, 10, 64, 256, 320])
        t = rng.randint(1, 8)
        kept = sorted((rng.randint(1, n) for _ in range(t)), reverse=True)
        if rng.random() < 0.3:  # repeated counts: one rung group spans several timesteps
            kept = sorted(kept[: max(1, t // 2)] * 2, reverse=True)
        cases.append((tuple(kept), rng.randint(1, n), n, rng.random() < 0.6))
    return cases


def _line_ladders() -> dict[int, dict]:
    """The cohort's line ladders: a 65,536-entry grid ranking is too long a Bend literal."""
    return {k: f for k, f in cohort().items() if f["scale"] == 1}


@cache
def budget_cases() -> list[tuple]:
    rows = [
        (tuple(f["kept"]), a * f["scale"], f["n"], f["strict"])
        for f in cohort().values()
        for a in ACQUIRED
    ]
    return rows + _synthetic()


@cache
def admit_cases() -> list[tuple]:
    """(budget case index, core size): the cohort's own core and the top rung's neighbours."""
    rows, rng = [], random.Random(4089)
    for i, (kept, a, n, strict) in enumerate(budget_cases()):
        top = py_budget((kept, a, n, strict))[-1]
        cores = {top - 1, top, top + 1, rng.randint(0, n)}
        if i < 3 * len(cohort()):
            cores.add(int(list(cohort().values())[i // 3]["core"].sum()))
        rows += [(i, c) for c in sorted(c for c in cores if c >= 0)]
    return rows


@cache
def select_cases() -> list[tuple]:
    """(ladder, rung, acquired mask): a centred and a scattered support of each M4Raw count."""
    rng = random.Random(4090)
    rows = []
    for k, f in _line_ladders().items():
        core = [bool(c) for c in f["core"].tolist()]
        for a in ACQUIRED:
            lo = (256 - a) // 2
            centred = [lo <= i < lo + a for i in range(256)]
            rest = rng.sample([i for i in range(256) if not core[i]], a - sum(core))
            scattered = [core[i] or i in rest for i in range(256)]
            for t in (0, k // 2, k - 1):
                rows += [(k, t, tuple(centred)), (k, t, tuple(scattered))]
    return rows


def py_budget(case: tuple, impl=alb.acquired_budget) -> list[int]:
    kept, a, n, strict = case
    return impl(torch.tensor(kept), torch.tensor([a]), n, strict=strict)[0].tolist()


def py_admit(case: tuple, impl=alb.core_budget_defect) -> list[int]:
    i, c = case
    kept, a, n, strict = budget_cases()[i]
    return [int(impl(c, torch.tensor(kept), n, a, strict=strict) is None)]


def _native_lines(ranking, timesteps, acquired):
    return alb.budget_lines(ranking.native, timesteps, acquired, strict=ranking.strict)


def py_select(case: tuple, impl=_native_lines) -> list[int]:
    k, t, acquired = case
    ranking = cohort()[k]["ranking"]
    lines = impl(ranking, torch.tensor([t]), torch.tensor([acquired]))[0]
    return [int(x) for x in lines[ranking.order].tolist()]


def _ranked(case: tuple) -> str:
    k, _, acquired = case
    f = cohort()[k]
    core = f["core"].tolist()
    return (
        "["
        + ", ".join(
            f"M.Line{{{bend_bool(acquired[i])}, {bend_bool(core[i])}}}"
            for i in f["ranking"].order.tolist()
        )
        + "]"
    )


def _nats(xs) -> str:
    return "[" + ", ".join(f"{int(x)}n" for x in xs) + "]"


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list]:
    """Two runs: the model's budgets, then admission and rung lines read off those budgets."""
    budgets = budget_cases()
    calls = [f"nats(M.budget({bend_bool(s)}, {_u32s(k)}, {a}, {n}))" for k, a, n, s in budgets]
    model = bend_cases(
        "acquired_budget", cases_program(calls, defs=_DEFS, returns="List<List<U32>>"), model=MODEL
    )
    calls = [
        f"bit(M.fits(U32.to_nat({c}), U32.to_nat({budgets[i][1]}), {_nats(model[i])}))"
        for i, c in admit_cases()
    ]
    row = {(budgets[i][0], budgets[i][1]): model[i] for i in range(len(budgets))}
    for k, t, acquired in select_cases():
        b = row[(tuple(cohort()[k]["kept"]), sum(acquired))][t]
        calls.append(f"flags(M.select({_ranked((k, t, acquired))}, {b}n))")
    out = bend_cases(
        "acquired_budget_lines",
        cases_program(calls, defs=_DEFS, returns="List<List<U32>>"),
        model=MODEL,
    )
    n = len(admit_cases())
    return {"budget": model, "admit": out[:n], "select": out[n:]}


def test_budget_matches_the_proven_model(bend_side) -> None:
    assert_agrees(budget_cases(), py_budget, bend_side["budget"])


def test_admission_matches_the_proven_model(bend_side) -> None:
    assert_agrees(admit_cases(), py_admit, bend_side["admit"])


def test_rung_lines_match_the_proven_model(bend_side) -> None:
    assert_agrees(select_cases(), py_select, bend_side["select"])


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers({s for *_, s in budget_cases()}, (True, False), "strictness")
    ties = {(k * a // n) % 2 for ks, a, n, _ in budget_cases() for k in ks if 2 * (k * a % n) == n}
    assert_covers(ties, (0, 1), "half-way tie to an even and to an odd quotient")
    assert_covers({x[0] for x in bend_side["admit"]}, (0, 1), "admission")
    assert_covers({sum(x) > 0 for x in bend_side["select"]}, (True,), "kept lines")
    lifted = [
        b != py_budget((k, a, n, False))
        for (k, a, n, s), b in zip(budget_cases(), bend_side["budget"], strict=True)
        if s
    ]
    assert_covers(lifted, (True, False), "lifted budget")


def test_cohort_ladders_hold_their_core_ranked_first() -> None:
    """The precondition of rung_keeps_the_core holds on every cohort ladder."""
    for k, f in cohort().items():
        rank = {int(x): i for i, x in enumerate(f["ranking"].order.tolist())}
        placed = sorted(rank[i] for i in torch.nonzero(f["core"]).flatten().tolist())
        assert placed == list(range(len(placed))), k


def _plain_rounding(kept, n_acquired, n, *, strict):
    return alb.acquired_budget(kept, n_acquired, n, strict=False)


def _no_step(kept, n_acquired, n, *, strict):
    return torch.round(kept[None, :] * n_acquired[:, None] / n).long()


def _half_up(kept, n_acquired, n, *, strict):
    plain = alb.acquired_budget(kept, n_acquired, n, strict=False)
    half = torch.floor(kept[None, :] * n_acquired[:, None] / n + 0.5).long()
    return half if not strict else half + (alb.acquired_budget(kept, n_acquired, n, strict=True) - plain)


_BUDGET = [_plain_rounding, _no_step, _half_up]


@pytest.mark.parametrize("fn", _BUDGET, ids=["plain_rounding", "no_step", "half_up"])
def test_planted_budget_mutant_is_caught(fn, bend_side) -> None:
    assert caught(py_budget, zip(budget_cases(), bend_side["budget"], strict=True), impl=fn)


def _admit_with(ok):
    """The owner's admission rule with its budget test replaced by ``ok(budget, n_core, densest, a)``."""

    def impl(n_core, kept, num_lines, min_acquired, *, strict):
        table = alb.acquired_budget(
            kept.reshape(-1), torch.tensor([min_acquired]), num_lines, strict=strict
        )[0]
        return None if ok(int(table[-1]), n_core, int(table[0]), min_acquired) else "refused"

    return impl


@pytest.mark.parametrize(
    "ok",
    [
        lambda budget, n_core, densest, a: budget >= n_core and densest <= a,
        lambda budget, n_core, densest, a: densest <= a,
    ],
    ids=["at_the_core", "no_core_test"],
)
def test_planted_admission_mutant_is_caught(ok, bend_side) -> None:
    assert caught(py_admit, zip(admit_cases(), bend_side["admit"], strict=True), impl=_admit_with(ok))


def _selects_unacquired(ranking, timesteps, acquired):
    return _native_lines(ranking, timesteps, torch.ones_like(acquired))


def test_planted_selection_mutant_is_caught(bend_side) -> None:
    assert caught(py_select, zip(select_cases(), bend_side["select"], strict=True), impl=_selects_unacquired)
