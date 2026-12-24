"""The step executor's accumulation matches the proven ownership model on every case.

Each case is a declared count and a step policy: every live ``IStepPolicy`` subclass with
its own class flag (DeepSpeed's engine-owned policy included), plus the flag shapes no
real policy has (truthy and falsy non-bool values, a MagicMock attribute, the literal
False, no attribute). The Python side builds a real ``StepExecutor`` and reads what it
negotiated, both at construction and after ``adopt_step_policy`` swaps the policy in; a
non-bool flag must raise ``TypeError`` (owner ruling 2026-12-07).
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, cases_program, caught, plant

import spectramr.infrastructure.distributed.deepspeed_backend.runtime
import spectramr.infrastructure.training.optimizers.amp_policy  # noqa: F401
from spectramr.infrastructure.training import accumulation_owner
from spectramr.infrastructure.training.step_executor import StepExecutor
from spectramr.infrastructure.training.strategy_interfaces import IStepPolicy

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "accumulation_owner" / "model.bend"
ATTR = "owns_gradient_accumulation"
ABSENT = object()
REFUSED = "refused"


def _subclasses(cls: type) -> list[type]:
    out = []
    for sub in cls.__subclasses__():
        out += [sub, *_subclasses(sub)]
    return out


LIVE = {
    c.__name__: c for c in _subclasses(IStepPolicy) if not getattr(c, "__abstractmethods__", ())
}
SHAPES = {
    "truthy one": 1,
    "falsy zero": 0,
    "none": None,
    "magic mock": MagicMock(),
    "literal false": False,
    "absent": ABSENT,
}
POLICIES = [*sorted(LIVE), *SHAPES]
REQUESTED = [-1, 0, 1, 2, 3, 8]
WHEN = ["construct", "adopt"]
CASES = list(itertools.product(REQUESTED, POLICIES, WHEN))


def _policy(name: str):
    if name in LIVE:
        return object.__new__(LIVE[name])
    value = SHAPES[name]
    return SimpleNamespace() if value is ABSENT else SimpleNamespace(**{ATTR: value})


def _refusing(fn):
    def run(*args):
        try:
            return tuple(fn(*args))
        except TypeError:
            return REFUSED

    return run


@_refusing
def _python_side(case) -> tuple[int, bool]:
    requested, name, when = case
    if when == "construct":
        ex = StepExecutor(
            amp_helper=None, amp_policy=_policy(name), gradient_accumulation_steps=requested
        )
    else:
        ex = StepExecutor(
            amp_helper=None, amp_policy=SimpleNamespace(), gradient_accumulation_steps=requested
        )
        ex.adopt_step_policy(_policy(name))
    return ex.gradient_accumulation_steps, ex._divides_loss


def _flag(name: str) -> str:
    value = getattr(_policy(name), ATTR, ABSENT)
    if value is ABSENT:
        return "M.Absent{}"
    if value is True or value is False:
        return f"M.Literal{{{value}{{}}}}"
    return "M.Other{}"


def _requested(n: int) -> str:
    return "M.Negative{}" if n < 0 else f"M.Count{{{n}n}}"


_OUT = (
    "def out(p: M.Plan) -> List<U32>:\n  match p:\n    case M.Plan{s, d}:\n"
    "      [U32.from_nat(s), Bool.to_u32(d)]\n    case M.Refused{}:\n      []\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list:
    calls = [f"out(M.plan({_requested(r)}, {_flag(p)}))" for r, p, _ in CASES]
    rows = bend_cases(
        "accumulation_owner",
        cases_program(calls, defs=_OUT, returns="List<List<U32>>"),
        model=MODEL,
    )
    return [(row[0], bool(row[1])) if row else REFUSED for row in rows]


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    assert "DeepSpeedStepPolicy" in LIVE and "AMPPolicy" in LIVE, sorted(LIVE)
    rows = dict(zip(CASES, bend_side, strict=True))
    assert_covers({rows[(8, "DeepSpeedStepPolicy", w)] for w in WHEN}, {(1, False)}, "engine-owned")
    assert_covers(set(bend_side), {(1, False), (8, True), (2, True), REFUSED}, "plan")
    for shape in ("truthy one", "falsy zero", "none", "magic mock"):
        assert {rows[(8, shape, w)] for w in WHEN} == {REFUSED}, shape
    for shape in ("literal false", "absent"):
        assert rows[(8, shape, "construct")] == (8, True), shape
    assert rows[(-1, "AMPPolicy", "construct")] == (1, False)


def _via(fn):
    return _refusing(lambda case: fn(case[0], _policy(case[1])))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "    if flag is True or flag is False:\n        return flag",
            "    if True:\n        return bool(flag)",
        ),
        (
            "    if flag is True or flag is False:\n        return flag",
            "    if True:\n        return flag is True",
        ),
        (
            "steps = 1 if policy_owns_accumulation(policy)",
            "steps = max(1, requested) if policy_owns_accumulation(policy)",
        ),
        (
            'getattr(policy, "owns_gradient_accumulation", False)',
            'getattr(policy, "owns_gradient_accumulation", True)',
        ),
        ("else max(1, requested)", "else requested"),
        ("AccumulationPlan(steps, steps > 1)", "AccumulationPlan(steps, steps > 0)"),
    ],
    ids=[
        "truthy_owns",
        "non_bool_falls_back_to_executor",
        "engine_keeps_count",
        "absent_owns",
        "no_clamp",
        "divides_at_one",
    ],
)
def test_planted_python_mutation_is_caught(old, new, bend_side) -> None:
    mutant = plant(accumulation_owner, old, new, "executor_accumulation")
    assert caught(_via(mutant), zip(CASES, bend_side, strict=True))
