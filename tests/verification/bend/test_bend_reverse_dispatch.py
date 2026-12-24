"""The reverse-loop decisions match the proven execute/reverse_dispatch model on every case.

Modes come from the live ``VALID_REVERSE_MODES``, writers from ``VALID_DC_METHODS`` plus the
unconstrained control, ``none`` and a misspelling, operators from ``SAMPLER_OPERATORS``.
Each Python decision is called as production calls it; one planted mutant per route
must disagree with the model.
"""

from __future__ import annotations

import itertools

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, cases_program, plant

from spectramr.infrastructure.physics.data_consistency import VALID_DC_METHODS
from spectramr.models.diffusion import (
    reverse_freeze,
    reverse_integrity_dc,
    reverse_operators,
)
from spectramr.models.diffusion.kspace_process import (
    VALID_REVERSE_MODES,
    magnitude_ceiling,
    measured_bin_bound,
    reverse_dispatch,
    reverse_rules,
    step_is_inert,
    terminal_overwrite,
)
from spectramr.models.diffusion.kspace_process.reverse_dispatch import (
    _REVERSE_LOOPS,
    reverse_loop_key,
)
from spectramr.models.diffusion.reverse_freeze import (
    require_reachable_freeze,
    validate_freeze_from_acceleration,
)
from spectramr.models.diffusion.reverse_integrity_dc import measured_bin_invariant
from spectramr.models.diffusion.reverse_operators import (
    SAMPLER_OPERATORS,
    refuse_inference_only_for_selection,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "execute" / "reverse_dispatch" / "model.bend"

MODES = {
    "additive": "Additive",
    "additive_normalized": "AdditiveNormalized",
    "replace_freeze": "ReplaceFreeze",
    "replace_freeze_dc": "ReplaceFreezeDc",
    "replace_freeze_dc_t0": "ReplaceFreezeDcT0",
    "reveal_refine_dc": "RevealRefineDc",
    "single_call_dc": "SingleCallDc",
    "support_ordered_dc": "SupportOrderedDc",
    "reveal_refine": "UnknownMode",
}
LOOPS = ["LAdditive", "LAdditiveNormalized", "LReplaceFreeze", "LReplaceFreezeDc", "LRevealRefine",
         "LSingleCall", "LSupportOrdered", "NoLoop", "CannotFreeze"]  # fmt: skip
#: The loop function each Bend loop names.
FUNCTIONS = {
    "LAdditive": "sample_additive",
    "LAdditiveNormalized": "sample_additive_normalized",
    "LReplaceFreeze": "sample_replace_freeze",
    "LReplaceFreezeDc": "sample_replace_freeze_dc",
    "LRevealRefine": "sample_reveal_refine",
    "LSingleCall": "sample_single_call",
    "LSupportOrdered": "sample_support_ordered",
}
#: A threshold value per class, against a ladder whose largest acceleration is 32.
MAX_ACCEL = 32.0
THRESHOLDS = {
    "ThrAbsent": None,
    "ThrNotNumber": "8",
    "ThrOutOfRange": 1.0,
    "ThrUnreachable": 64.0,
    "ThrReachable": 8.0,
}
FREEZES = ["NoThreshold", "Armed", "FUnread", "FNotNumber", "FOutOfRange", "FUnreachable"]
FREEZE_CODES = {"unread": "FUnread", "not_number": "FNotNumber", "out_of_range": "FOutOfRange",
                "unreachable": "FUnreachable"}  # fmt: skip
WRITERS = {
    "hard": "WHard",
    "soft": "WSoft",
    "noise_adjusted": "WNoiseAdjusted",
    "adaptive": "WAdaptive",
    "kan_adaptive": "WKanAdaptive",
    "target_aware_fsdc": "WTargetAware",
    "noise_adaptive": "WNoiseAdaptive",
    "wiener_gain": "WWienerGain",
    "whitened_guard": "WWhitenedGuard",
    "unconstrained": "WUnconstrained",
    "none": "WNone",
    "wiener": "WUnknown",
}
BOUNDS = {"unbounded": "Unbounded", "max_ceil_measured": "MaxCeilMeasured"}
INVS = {"observed_pinned": "ObservedPinned", "whitened_guard": "GuardDisc",
        "wiener_gain": "WienerGainInv", "measured_ceiling": "MeasuredCeiling",
        "observed_discrepancy": "ObservedDiscrepancy"}  # fmt: skip
OPS = {
    "data_consistency": "DataConsistency",
    "decay_envelope": "DecayEnvelope",
    "projection": "Projection",
    "fitted_trust": "FittedTrust",
    "step_noise": "StepNoise",
    "envelope": "UnknownOp",
}
B = (True, False)


def _enc(names: list[str], typ: str) -> str:
    """``out_<typ>(x) -> U32``: each constructor's index in ``names``."""
    body = "".join(f"    case M.{n}{{}}:\n      {i}\n" for i, n in enumerate(names))
    return f"def out_{typ}(x: M.{typ}) -> U32:\n  match x:\n{body}\n"


_RUN = (
    "def out_Run(x: M.Run) -> U32:\n  match x:\n"
    "    case M.Runs{+l}:\n      out_Loop(l)\n"
    "    case M.Refused{+f}:\n      refused(f)\n\n"
)
# A refusal is 100 + its Freeze index (Bend literals: no arithmetic on U32 here).
_REFUSED = "def refused(x: M.Freeze) -> U32:\n  match x:\n" + "".join(
    f"    case M.{n}{{}}:\n      {100 + i}\n" for i, n in enumerate(
        ["NoThreshold", "Armed", "FUnread", "FNotNumber", "FOutOfRange", "FUnreachable"])
) + "\n"  # fmt: skip
_BOOL = "def out_Bool(x: Bool) -> U32:\n  match x:\n    case True{}:\n      1\n    case False{}:\n      0\n\n"
DEFS = (
    _enc(LOOPS, "Loop") + _REFUSED + _RUN + _BOOL
    + _enc(["Unbounded", "MaxCeilMeasured", "NoBound"], "Bound")
    + _enc([*INVS.values(), "NoInvariant"], "Inv")
)  # fmt: skip


def bb(flag: bool) -> str:
    return "True{}" if flag else "False{}"


# The Python side of each decision, with the production function injectable for mutants.
def py_loop(case, key=reverse_loop_key) -> int:
    mode, frozen = case
    try:
        fn = _REVERSE_LOOPS[key(mode, frozen)]
    except ValueError as err:
        return LOOPS.index("NoLoop" if "no reverse loop" in str(err) else "CannotFreeze")
    except KeyError:
        return LOOPS.index("NoLoop")
    return LOOPS.index(next(k for k, v in FUNCTIONS.items() if v == fn.__name__))


def py_freeze_code(mode, cls, validate=validate_freeze_from_acceleration) -> str:
    try:
        threshold = validate(mode, THRESHOLDS[cls])
        require_reachable_freeze(threshold, MAX_ACCEL)
    except ValueError as err:  # a planted copy raises its own FreezeThresholdError class
        return FREEZE_CODES[err.code]
    return "NoThreshold" if threshold is None else "Armed"


def py_run(case, validate=validate_freeze_from_acceleration, key=reverse_loop_key) -> int:
    mode, cls, reaches = case
    code = py_freeze_code(mode, cls, validate)
    if code not in ("NoThreshold", "Armed"):
        return 100 + FREEZES.index(code)
    return py_loop((mode, code == "Armed" and reaches), key)


def py_inert(case, inert=step_is_inert) -> int:
    hard, per_step, reveals, mode, frozen, last = case
    overwrite = terminal_overwrite(mode, frozen, last)
    return int(inert("hard" if hard else "soft", "per_step" if per_step else "unconstrained",
                     reveals, overwrite))  # fmt: skip


def py_ceiling(writer, bound=measured_bin_bound) -> int:
    try:
        return ["Unbounded", "MaxCeilMeasured"].index(BOUNDS[bound(writer)])
    except ValueError:
        return 2


def py_invariant(case, invariant=measured_bin_invariant) -> int:
    writer, fitted = case
    names = [*INVS.values(), "NoInvariant"]
    try:
        return names.index(INVS[invariant(writer, "fitted_decay" if fitted else "measured")])
    except ValueError:
        return names.index("NoInvariant")


def py_refuses(op, refuse=refuse_inference_only_for_selection) -> int:
    try:
        refuse(frozenset({op}))
    except ValueError:
        return 1
    return 0


LOOP_CASES = list(itertools.product(MODES, B))
RUN_CASES = list(itertools.product(MODES, THRESHOLDS, B))
INERT_CASES = list(itertools.product(B, B, B, MODES, B, B))
INV_CASES = list(itertools.product(WRITERS, B))
SECTIONS = {
    "loop": (LOOP_CASES, py_loop),
    "run": (RUN_CASES, py_run),
    "inert": (INERT_CASES, py_inert),
    "ceiling": (list(WRITERS), py_ceiling),
    "invariant": (INV_CASES, py_invariant),
    "refuses": (list(OPS), py_refuses),
}


def _calls() -> list[str]:
    calls = [f"out_Loop(M.loop(M.{MODES[m]}{{}}, {bb(f)}))" for m, f in LOOP_CASES]
    calls += [f"out_Run(M.run(M.{MODES[m]}{{}}, M.{t}{{}}, {bb(r)}))" for m, t, r in RUN_CASES]
    calls += [
        f"out_Bool(M.inert({bb(h)}, {bb(p)}, {bb(r)}, M.{MODES[m]}{{}}, {bb(f)}, {bb(lst)}))"
        for h, p, r, m, f, lst in INERT_CASES
    ]
    calls += [f"out_Bound(M.ceiling(M.{WRITERS[w]}{{}}))" for w in WRITERS]
    calls += [f"out_Inv(M.invariant(M.{WRITERS[w]}{{}}, {bb(f)}))" for w, f in INV_CASES]
    calls += [f"out_Bool(M.refuses(M.{OPS[o]}{{}}))" for o in OPS]
    return calls


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list[int]]:
    flat = bend_cases("reverse_dispatch", cases_program(_calls(), defs=DEFS), model=MODEL)
    out, at = {}, 0
    for name, (cases, _) in SECTIONS.items():
        out[name] = flat[at : at + len(cases)]
        at += len(cases)
    assert at == len(flat)
    return out


def test_the_model_vocabulary_is_the_live_one() -> None:
    assert {m for m, c in MODES.items() if c != "UnknownMode"} == set(VALID_REVERSE_MODES)
    assert set(VALID_REVERSE_MODES) == set(_REVERSE_LOOPS)
    assert {fn.__name__ for fn in _REVERSE_LOOPS.values()} == set(FUNCTIONS.values())
    named = {w for w, c in WRITERS.items() if c not in ("WUnknown", "WNone", "WUnconstrained")}
    assert named == set(VALID_DC_METHODS)
    assert {o for o, c in OPS.items() if c != "UnknownOp"} == set(SAMPLER_OPERATORS)


@pytest.mark.parametrize("section", sorted(SECTIONS))
def test_python_matches_the_proven_model(section: str, bend_side) -> None:
    cases, python = SECTIONS[section]
    assert_agrees(cases, python, bend_side[section])


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side["loop"], range(len(LOOPS)), "loop")
    assert_covers(
        bend_side["run"], [100 + FREEZES.index(f) for f in FREEZE_CODES.values()], "refusal"
    )
    assert_covers(bend_side["run"], [LOOPS.index("LReplaceFreezeDc"), LOOPS.index("LRevealRefine")])
    assert_covers(bend_side["inert"], [0, 1], "inert outcome")
    assert_covers(bend_side["ceiling"], [0, 1, 2], "ceiling")
    assert_covers(bend_side["invariant"], range(len(INVS) + 1), "invariant")
    assert_covers(bend_side["refuses"], [0, 1], "selector outcome")


MUTANTS = {
    "frozen_ignored": ("loop", reverse_dispatch, "    return FROZEN_REVERSE_MODE\n",
                       "    return reverse_mode\n", "reverse_loop_key", "key"),
    "threshold_read_anywhere": ("run", reverse_freeze, "    if reverse_mode not in FREEZABLE_REVERSE_MODES:",
                                "    if False:", "validate_freeze_from_acceleration", "validate"),
    "terminal_rewrite_skipped": ("inert", reverse_rules, " and not reveals and not overwrite",
                                 " and not reveals", "step_is_inert", "inert"),
    "unknown_writer_is_a_blend": ("ceiling", magnitude_ceiling,
                                  "if writer not in VALID_DC_METHODS and writer != UNCONSTRAINED_WRITER:",
                                  "if False:", "measured_bin_bound", "bound"),
    "fitted_trust_ignored": ("invariant", reverse_integrity_dc, '    if dc_trust == "fitted_decay":',
                             "    if False:", "measured_bin_invariant", "invariant"),
    "noise_trained": ("refuses", reverse_operators, '"step_noise": "inference_only",',
                      '"step_noise": "train",', "refuse_inference_only_for_selection", "refuse"),
    "envelope_untrained": ("refuses", reverse_operators, '"decay_envelope": "train",',
                           '"decay_envelope": "inference_only",',
                           "refuse_inference_only_for_selection", "refuse"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutation_is_caught(name: str, bend_side) -> None:
    section, module, old, new, fn, kw = MUTANTS[name]
    mutant = plant(module, old, new, fn)
    cases, python = SECTIONS[section]
    got = [python(c, **{kw: mutant}) for c in cases]
    assert got != bend_side[section]
