"""The step-ladder round trip matches ``construct/time_conditioning``.

The kspace_filling arm's accelerator, built through ``accelerator_kwargs_from_config``,
and three variants of its ladder (a duplicate, one rung too many, every other rung),
against ``rung_for_acceleration``. Ladder values reach Bend as equality-class ids only.
"""

from __future__ import annotations

import textwrap

import pytest
from bend_toolchain import BEND_ROOT, REPO, assert_agrees, assert_covers, caught, plant

from spectramr.infrastructure.physics import sampling
from spectramr.models.diffusion import cold_rung
from tests.unit.infrastructure.training.strategies._diffusion_source import method_source

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "time_conditioning" / "model.bend"
ARM = REPO / "experiments/inprogress/kspace_filling/experiment_11_adam_eps.yaml"
NOT_DECLARED, UNREALISED, MISMATCH = 1000, 2000, 3000


def _arm_accelerator():
    from spectramr.config.settings import TrainingSettings
    from spectramr.models.diffusion.kspace_process import accelerator_kwargs_from_config

    s = TrainingSettings.from_yaml(str(ARM))
    acq = s.data.acquisition
    pattern, kw = accelerator_kwargs_from_config(
        s.undersampling, phase_encode_axis=None if acq is None else acq.phase_encode_axis
    )
    return pattern, kw, int(s.training.diffusion.timesteps)


PATTERN, KWARGS, T = _arm_accelerator()
REAL = list(KWARGS["acceleration_range"])
LADDERS = {
    "real": REAL,
    "duplicate": [*REAL[:5], REAL[4], *REAL[6:]],
    "too_long": [*REAL[:17], (REAL[16] + REAL[17]) / 2, *REAL[17:]],
    "every_other": REAL[::2],
    # Entries 1e-4 apart: distinct under the schedule's 1e-6, so a looser tolerance merges them.
    "near_pair": [*REAL[:6], REAL[5] + 1e-4, *REAL[7:]],
    # 36 rungs over 35 timesteps skip rung 17, whose centre decodes to the rung 1e-4 above it.
    "near_long": [*REAL[:18], REAL[17] + 1e-4, *REAL[18:]],
}
NEAR_MISS = 1e-4


def ids(ladder: list[float]) -> list[int]:
    """Each value's equality class (the schedule's 1e-6), numbered by first appearance."""
    reps: list[float] = []
    out = []
    for r in ladder:
        hit = next((i for i, x in enumerate(reps) if abs(x - r) < 1e-6), None)
        if hit is None:
            reps.append(r)
            hit = len(reps) - 1
        out.append(hit)
    return out


# (ladder name, kind, arg): kind "label" asks for t's rung id, "train" for the sampler's
# timestep of t's rung, "ask" for the sampler's timestep of ladder entry j, "off" for an
# acceleration outside the ladder, "near" for one NEAR_MISS above entry 10 (still outside it).
CASES = [
    *((k, kind, t) for k in LADDERS for kind in ("label", "train") for t in range(T)),
    *((k, "ask", j) for k, lad in LADDERS.items() for j in range(len(lad))),
    *((k, "off", 0) for k in LADDERS),
    *((k, "near", 0) for k in LADDERS),
]


def _rung_code(acc, r: float, rung_fn) -> int:
    try:
        rung = rung_fn(acc, r, T)
    except ValueError:
        return UNREALISED
    # By value: a planted cold_rung brings its own RungStatus class.
    if rung.status.value == cold_rung.RungStatus.NOT_DECLARED.value:
        return NOT_DECLARED
    if rung.status.value == cold_rung.RungStatus.ROUND_TRIP_MISMATCH.value:
        return MISMATCH
    return int(rung.timestep)


def python_side(case, rung_fn=None) -> int:
    name, kind, arg = case
    rung_fn = rung_fn or cold_rung.rung_for_acceleration
    ladder = LADDERS[name]
    acc = sampling.create_kspace_accelerator(
        PATTERN, num_timesteps=T, **{**KWARGS, "acceleration_range": ladder}
    )
    if kind == "off":
        return _rung_code(acc, max(ladder) + 1.5, rung_fn)
    if kind == "near":
        return _rung_code(acc, ladder[10] + NEAR_MISS, rung_fn)
    if kind == "ask":
        return _rung_code(acc, ladder[arg], rung_fn)
    r = acc.get_acceleration_factor(arg)
    if kind == "label":
        return ids([*ladder, r])[-1]
    return _rung_code(acc, r, rung_fn)


def _call(case) -> str:
    name, kind, arg = case
    xs = ids(LADDERS[name])
    lit = "[" + ", ".join(map(str, xs)) + "]"
    if kind == "label":
        return f"M.label({lit}, {arg}, {T - 1})"
    if kind == "train":
        return f"rcode(M.sampler({lit}, M.label({lit}, {arg}, {T - 1}), {T - 1}))"
    v = xs[arg] if kind == "ask" else max(xs) + 1  # off and near: a class on no rung
    return f"rcode(M.sampler({lit}, {v}, {T - 1}))"


DEFS = (
    "def rcode(r: M.Rung) -> U32:\n  match r:\n    case M.At{+t}:\n      t\n"
    f"    case M.NotDeclared{{}}:\n      {NOT_DECLARED}\n"
    f"    case M.Unrealised{{}}:\n      {UNREALISED}\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [_call(c) for c in CASES]
    chunks = [calls[i : i + 100] for i in range(0, len(calls), 100)]
    program = (
        "import Base\nimport ./model.bend as M\n\n"
        + DEFS
        + "".join(
            f"\ndef part{k}() -> List<U32>:\n  [" + ", ".join(chunk) + "]\n"
            for k, chunk in enumerate(chunks)
        )
        + "\ndef main() -> List<List<U32>>:\n  ["
        + ", ".join(f"part{k}()" for k in range(len(chunks)))
        + "]\n"
    )
    return [x for part in bend_cases("time_ladder", program, model=MODEL) for x in part]


def test_the_law_ladder_is_the_arms_ladder() -> None:
    """The laws prove the round trip on 35 distinct rungs over 35 timesteps: this arm's."""
    assert T == 35 and ids(REAL) == list(range(35))


def test_the_near_ladders_are_distinct_between_the_two_tolerances() -> None:
    """Their closest pair sits between 1e-6 and 1e-3: a 1e-3 reading would merge it."""
    for name in ("near_pair", "near_long"):
        lad = LADDERS[name]
        assert len(set(ids(lad))) == len(lad), name
        gaps = [abs(a - b) for i, a in enumerate(lad) for b in lad[i + 1 :]]
        assert 1e-6 < min(gaps) < 1e-3, (name, min(gaps))


def test_the_ladder_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, python_side, bend_side)
    assert_covers(bend_side, {NOT_DECLARED, UNREALISED, T - 1}, "ladder route")


def test_training_and_sampler_disagree_only_off_the_real_ladder(bend_side) -> None:
    """The real ladder round-trips at every t; the duplicate and short variants do not."""
    rows = zip(CASES, bend_side, strict=True)
    bad = {c[0] for c, b in rows if c[1] == "train" and b != c[2]}
    assert bad == {"duplicate", "every_other"}, bad


def _planted_method(cls, name: str, old: str, new: str):
    src = textwrap.dedent(method_source(getattr(cls, name)))
    assert src.count(old) == 1, f"the mutant no longer applies once: {old!r}"
    space = dict(getattr(cls, name).__globals__)
    exec(compile(src.replace(old, new), sampling.__file__, "exec"), space)
    return space[name]


MUTANTS = {
    "inverse_rounds_down": ("timestep_for_acceleration", "ratio = (idx + 0.5) / steps",
                            "ratio = idx / steps"),
    "forward_index_scaled_wrong": ("get_acceleration_factor",
                                   "idx = min(int(ratio * steps), steps - 1)",
                                   "idx = min(int(ratio * (steps - 1)), steps - 1)"),
    "unrealised_snaps": ("timestep_for_acceleration",
                         "if abs(float(realised) - float(acceleration)) > 1e-6:", "if False:"),
}  # fmt: skip


# The 1e-6 tolerance is an inline literal in three places; each is loosened to 1e-3 here.
MUTANTS |= {
    "match_tolerance_loosened": (
        "timestep_for_acceleration",
        "if abs(float(r) - float(acceleration)) < 1e-6:",
        "if abs(float(r) - float(acceleration)) < 1e-3:",
    ),
    "realised_tolerance_loosened": (
        "timestep_for_acceleration",
        "if abs(float(realised) - float(acceleration)) > 1e-6:",
        "if abs(float(realised) - float(acceleration)) > 1e-3:",
    ),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_ladder_mutant_is_caught(name, bend_side, monkeypatch) -> None:
    method, old, new = MUTANTS[name]
    fn = _planted_method(sampling.KSpaceAccelerator, method, old, new)
    monkeypatch.setattr(sampling.KSpaceAccelerator, method, fn)
    assert caught(python_side, zip(CASES, bend_side, strict=True))


def test_planted_undeclared_rung_sampled_is_caught(bend_side) -> None:  # NotDeclared
    fn = plant(
        cold_rung,
        "return Rung(RungStatus.NOT_DECLARED, requested, error=exc)",
        "return Rung(RungStatus.OK, requested, 0, requested)",
        "rung_for_acceleration",
    )
    assert caught(python_side, zip(CASES, bend_side, strict=True), rung_fn=fn)


def test_planted_declared_tolerance_loosened_is_caught(bend_side) -> None:  # NotDeclared
    fn = plant(
        cold_rung,
        "any(abs(float(r) - float(level)) < 1e-6 for r in declared)",
        "any(abs(float(r) - float(level)) < 1e-3 for r in declared)",
        "rung_for_acceleration",
    )
    assert caught(python_side, zip(CASES, bend_side, strict=True), rung_fn=fn)
