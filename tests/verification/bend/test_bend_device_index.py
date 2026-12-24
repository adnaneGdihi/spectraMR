"""``resolve_compute_device`` against the count-aware model ``decide_indexed`` (proposed laws).

The host's CUDA device count is a model input; Python is given ``cuda_available = count > 0``.
Every route agrees except one: an explicit ``cuda:N`` at or past the count, which the model
refuses and no Python code checks today. That route is a strict xfail, so it turns red
the day the check lands and the xfail must go.
"""

from __future__ import annotations

import itertools
import re

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool, cases_program
from test_bend_device_contract import _OUT, CUDA, REFUSED, _env_class, _python_side, _spec_class

from spectramr.core import compute_device as cd

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "runtime" / "device_contract" / "model.bend"

SPECS = ["cuda", "CUDA", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "cuda:x", "auto", "cpu", "mps"]
COUNTS = [0, 1, 2, 3]
CASES = list(
    itertools.product(SPECS, ["train", "report"], COUNTS, [True, False], ["", "1", "maybe"])
)


def _index(spec: str) -> int | None:
    m = re.fullmatch(r"cuda:([0-9]+)", spec.strip().lower())
    return int(m.group(1)) if m else None


def _out_of_range(case) -> bool:
    idx = _index(case[0])
    return idx is not None and idx >= case[2]


def _python(case, resolve=cd.resolve_compute_device) -> int:
    spec, pipeline, count, mps, env = case
    return _python_side((spec, pipeline, count > 0, mps, env), resolve=resolve)


def _bend_call(case) -> str:
    spec, pipeline, count, mps, env = case
    idx = _index(spec)
    at = "M.NoIndex{}" if idx is None else f"M.At{{U32.to_nat({idx})}}"
    return (
        f"out(M.decide_indexed({_spec_class(spec)}, {at}, "
        f"{bend_bool(pipeline in cd.HEAVY_PIPELINES)}, {bend_bool(count > 0)}, "
        f"{bend_bool(mps)}, U32.to_nat({count}), {_env_class(env)}))"
    )


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [_bend_call(c) for c in CASES]
    return bend_cases("device_index", cases_program(calls, defs=_OUT), model=MODEL)


def _split(bend_side, out_of_range: bool):
    rows = [
        (c, b) for c, b in zip(CASES, bend_side, strict=True) if _out_of_range(c) is out_of_range
    ]
    return [c for c, _ in rows], [b for _, b in rows]


def test_python_matches_the_model_on_every_index_it_has(bend_side) -> None:
    cases, bend = _split(bend_side, out_of_range=False)
    assert_agrees(cases, _python, bend)


def test_the_model_refuses_every_index_past_the_count(bend_side) -> None:
    _, bend = _split(bend_side, out_of_range=True)
    assert set(bend) == {REFUSED}


@pytest.mark.xfail(
    strict=True,
    reason="open finding: resolve_compute_device takes no device count, so cuda:N >= count runs",
)
def test_python_refuses_every_index_past_the_count(bend_side) -> None:
    cases, bend = _split(bend_side, out_of_range=True)
    assert_agrees(cases, _python, bend)


def test_cases_cover_every_route(bend_side) -> None:
    pairs = {(_index(c[0]), c[2]) for c in CASES if _index(c[0]) is not None}
    assert {(2, 2), (1, 2), (0, 0), (0, 1)} <= pairs  # idx == count and idx == count - 1
    indexed = [b for c, b in zip(CASES, bend_side, strict=True) if _index(c[0]) is not None]
    assert_covers(indexed, {CUDA, REFUSED})
    _, bend = _split(bend_side, out_of_range=False)
    assert CUDA in bend and REFUSED in bend


def _only_device_0(spec, **kw):
    """A shell that admits only cuda:0: refuses every in-range index above it."""
    if (_index(spec) or 0) > 0:
        raise ValueError(spec)
    return cd.resolve_compute_device(spec, **kw)


def test_planted_python_mutation_is_caught(bend_side) -> None:
    cases, bend = _split(bend_side, out_of_range=False)
    assert [_python(c, resolve=_only_device_0) for c in cases] != bend
