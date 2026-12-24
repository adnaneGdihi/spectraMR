"""The ladder's schedule decides as the proven model of ``construct/acquired_budget``.

The step schedule's rung at every timestep of the cohort ladders (and of every pairing of
their lengths), the training floor of each cohort process, the curriculum cap and the
range ``sample_timesteps`` draws from, and the support every registered mask family's
budget counts over.
"""

from __future__ import annotations

import copy
import inspect
import itertools
import logging
import types
from types import SimpleNamespace

import pytest
import torch
from bend_toolchain import (
    BEND_ROOT,
    assert_agrees,
    assert_covers,
    bend_bool,
    cases_program,
    caught,
    plant,
)
from test_bend_acquired_budget import cohort

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics import sampling
from spectramr.infrastructure.training.strategies.diffusion import timesteps
from spectramr.models.diffusion.kspace_process import (
    KSpaceUndersamplingProcess,
    ladder_declared,
    process_budget,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "acquired_budget" / "model.bend"
SIZES = (24, 28, 29, 31, 35)
SUPPORT = {"lines": 0, "bins": 1, "none": 2}
REFUSED = [-1, -1]
_DEFS = """def n(+x: Nat) -> U32:
  U32.from_nat(x)

def b(x: Bool) -> U32:
  match x:
    case True{}:
      1
    case False{}:
      0

def s(x: M.Support) -> U32:
  match x:
    case M.Lines{}:
      0
    case M.Bins{}:
      1
    case M.NoSupport{}:
      2
"""


def index_cases() -> list[tuple[int, int, int]]:
    return [(k, tt, t) for k, tt in itertools.product(SIZES, SIZES) for t in range(tt)]


def _step_accelerator(k: int, tt: int, cls=None):
    inner = copy.copy(
        cohort()[35]["process"].mask_generator._get_accelerator("density_nested").accelerator
    )
    if cls is not None:
        inner.get_acceleration_factor = types.MethodType(cls.get_acceleration_factor, inner)
    inner.acceleration_range = [1.0 + 0.5 * i for i in range(k)]
    inner.num_timesteps = tt
    return inner


def py_index(case: tuple, cls=None) -> int:
    k, tt, t = case
    inner = _step_accelerator(k, tt, cls)
    return inner.acceleration_range.index(inner.get_acceleration_factor(t))


def floor_cases() -> list[tuple]:
    return [(k, identity) for k in cohort() for identity in (False, True)]


def py_floor(case: tuple, cls=KSpaceUndersamplingProcess) -> int:
    k, identity = case
    process = copy.copy(cohort()[k]["process"])
    process.train_identity_rung = identity
    return cls.min_meaningful_timestep(process)


def _undersampled(k: int) -> bool:
    process = cohort()[k]["process"]
    return (
        float(process.mask_generator._get_accelerator(process.mask_type).get_acceleration_factor(0))
        > 1.0 + 1e-6
    )


CAPS = [
    (tt, tl, start, rate, it)
    for tt in (35, 24, 4, 3, 2, 1)
    for tl in (0, 1)
    for start, rate in ((0, 0.0), (5, 0.01), (40, 0.5), (2, 0.004))
    for it in (0, 10, 1000, 10000)
]
#: Draws with the curriculum on (the CAPS) and with none, down to a two-step horizon.
DRAWS = [(*c, True) for c in CAPS] + [
    (tt, tl, 0, 0.0, 0, False) for tt in (35, 3, 2, 1) for tl in (0, 1)
]


def _strategy(tt: int, tl: int, start: int, rate: float, effective: bool = True) -> SimpleNamespace:
    state = SimpleNamespace(effective=effective, start_timestep=start, ramp_rate=rate)
    return SimpleNamespace(
        num_timesteps=tt,
        device="cpu",
        _min_meaningful_timestep=lambda: tl,
        _resolve_curriculum_once=lambda: state,
        generator_model=SimpleNamespace(training=True),
        config=SimpleNamespace(training=SimpleNamespace(timestep_sampling_strategy="uniform")),
    )


def py_cap(case: tuple, cls=timesteps) -> int:
    tt, tl, start, rate, it = case
    return cls._curriculum_timestep_cap(_strategy(tt, tl, start, rate), it)


def py_draw(case: tuple, cls=timesteps) -> list[int]:
    """The observed draw range [min, max + 1) over 20,000 seeded uniform draws."""
    tt, tl, start, rate, it, effective = case
    stub = _strategy(tt, tl, start, rate, effective)
    stub._curriculum_timestep_cap = lambda i: timesteps._curriculum_timestep_cap(stub, i)
    torch.manual_seed(0)
    try:
        drawn = cls.sample_timesteps(stub, 20000, it, parent=lambda: REFUSED)
    except ConfigurationError:
        return REFUSED
    except RuntimeError:  # torch refuses an empty randint range
        return [-2, -2]
    return [int(drawn.min()), int(drawn.max()) + 1]


def _families() -> list[tuple[str, KSpaceUndersamplingProcess]]:
    out = []
    logging.disable(logging.WARNING)
    try:
        for name in sorted(sampling.registry._ACCELERATOR_REGISTRY):
            for kw in ({"mask_direction": "phase", "phase_encode_axis": -1}, {}):
                try:
                    process = KSpaceUndersamplingProcess(
                        num_timesteps=4, mask_type=name, max_acceleration=4.0, **kw
                    )
                    _ = process.trajectory_family  # the accelerator is built on first use
                    out.append((name, process))
                    break
                except (ValueError, TypeError):
                    continue
    finally:
        logging.disable(logging.NOTSET)
    return out


FAMILIES = _families()


def _kind(process) -> str:
    if process.line_dim is not None:
        return "M.LineFamily{}"
    return "M.TrajectoryFamily{}" if process.trajectory_family else "M.GridFamily{}"


def py_support(process, cls=KSpaceUndersamplingProcess) -> int:
    support = cls.acquired_support(process, torch.ones(1, 2, 16, 16, dtype=torch.complex64))
    return SUPPORT["none" if support is None else "bins" if support.shape[-1] == 256 else "lines"]


def _cap(tl: int, tt: int, st: int, r: float, it: int) -> str:
    return f"M.cap({tl}n, U32.to_nat({tt}), U32.to_nat({int(st + it * r)}))"


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list]:
    parts = {
        "index": [f"M.rung_index({t}, {k}, {tt})" for k, tt, t in index_cases()],
        "floor": [
            f"n(M.t_low({bend_bool(i)}, {bend_bool(_undersampled(k))}))" for k, i in floor_cases()
        ],
        "cap": [f"n({_cap(tl, tt, st, r, it)})" for tt, tl, st, r, it in CAPS],
        "draw": [
            f"n(M.high({tl}n, {_cap(tl, tt, st, r, it) if on else f'U32.to_nat({tt})'}, U32.to_nat({tt})))"
            for tt, tl, st, r, it, on in DRAWS
        ],
        "drawn": [
            f"b(M.admitted({tl}n, M.high({tl}n, {_cap(tl, tt, st, r, it) if on else f'U32.to_nat({tt})'}, "
            f"U32.to_nat({tt}))))"
            for tt, tl, st, r, it, on in DRAWS
        ],
        "support": [f"s(M.support({_kind(p)}))" for _, p in FAMILIES],
    }
    out = bend_cases(
        "acquired_schedule",
        cases_program([c for v in parts.values() for c in v], defs=_DEFS),
        model=MODEL,
    )
    res, i = {}, 0
    for key, calls in parts.items():
        res[key], i = out[i : i + len(calls)], i + len(calls)
    rows = zip(DRAWS, res["draw"], res.pop("drawn"), strict=True)
    res["draw"] = [[row[1], hi] if ok else REFUSED for row, hi, ok in rows]
    return res


def test_rung_index_matches_the_proven_model(bend_side) -> None:
    assert_agrees(index_cases(), py_index, bend_side["index"])


def test_floor_matches_the_proven_model(bend_side) -> None:
    assert_agrees(floor_cases(), py_floor, bend_side["floor"])


def test_cap_and_draws_match_the_proven_model(bend_side) -> None:
    assert_agrees(CAPS, py_cap, bend_side["cap"])
    assert_agrees(DRAWS, py_draw, bend_side["draw"])


def test_support_matches_the_proven_model(bend_side) -> None:
    assert_agrees([p for _, p in FAMILIES], py_support, bend_side["support"])


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side["support"], SUPPORT.values(), "support kind")
    assert_covers(bend_side["floor"], (0, 1), "floor")
    assert_covers(
        {(i, _undersampled(k)) for k, i in floor_cases()}, itertools.product((0, 1), (0, 1))
    )
    assert len(cohort()) == 5 and all(len(f["kept"]) == k for k, f in cohort().items())


def test_a_short_horizon_draws_below_t_or_is_refused() -> None:
    """T = 2 with the floor at 1 drew t = 2 = T before the fix; T = 1 has no timestep left."""
    assert py_draw((2, 1, 0, 0.0, 0, False)) == [1, 2]
    assert py_draw((1, 1, 0, 0.0, 0, False)) == REFUSED


_CAP = "return min(self.num_timesteps, max(self._min_meaningful_timestep() + 2, 2, capped))"
_HIGH = "        high = min(self.num_timesteps, max(t_low + 2, high))"
_CLS, _PROC = "DiffusionTrainingStrategy", "KSpaceUndersamplingProcess"
_DRAW = (py_draw, "draw", lambda: DRAWS)
# fmt: off
_MUTANTS = {
    "rung_index": (sampling.schedule, "idx = min(int(ratio * steps), steps - 1)",
                   "idx = min(int(ratio * (steps - 1)) + 1, steps - 1)", "get_acceleration_factor", py_index, "index", index_cases),
    "identity_floor": (ladder_declared, "    if self.train_identity_rung:\n        return 0",
                       "    if self.train_identity_rung:\n        pass", "min_meaningful_timestep", py_floor, "floor", floor_cases),
    "cap_floor": (timesteps, _CAP, "return min(self.num_timesteps, max(2, capped))", "_curriculum_timestep_cap", py_cap, "cap", lambda: CAPS),
    "cap_past_t": (timesteps, _CAP, "return max(self._min_meaningful_timestep() + 2, 2, capped)", "_curriculum_timestep_cap", py_cap, "cap", lambda: CAPS),
    "draw_past_t": (timesteps, _HIGH, "        high = max(t_low + 2, high)", "sample_timesteps", *_DRAW),
    "empty_range_drawn": (timesteps, "        if high <= t_low:", "        if False:", "sample_timesteps", *_DRAW),
    "grid_bypass": (process_budget, "    if self.budgets_bins:", "    if False:", "acquired_support", py_support, "support",
                    lambda: [p for _, p in FAMILIES]),
}
# fmt: on


@pytest.mark.parametrize("mutant", sorted(_MUTANTS))
def test_planted_python_mutant_is_caught(mutant, bend_side) -> None:
    module, old, new, name, fn, key, cases = _MUTANTS[mutant]
    cls = plant(module, old, new, name)
    if inspect.isfunction(cls):  # a planted module function stands in for the class that binds it
        cls = SimpleNamespace(**{name: cls})
    assert caught(fn, zip(cases(), bend_side[key], strict=True), cls=cls)
