"""``target_composition_refusals`` and ``ordered_pair_from_code`` match the proven model.

Refusals: every combination of the schema's own Literal values (``target_mode``,
``val_target_mode``, ``input_repetition``, ``n2n_pairing``, ``coils.processing_mode``),
the dataset types (m4raw, its sibling M4Raw types, one canonical type outside M4Raw) and
the Boolean facts runs through the production function;
each reason it returns is mapped to its route by the reason's own wording and compared
with the model's route vector. The pair code: every code of n = 1..4 repetitions.
The served repetitions are compared in ``test_bend_target_composition_serving.py``.
"""

from __future__ import annotations

import itertools
import json
from typing import get_args

import pytest
from bend_toolchain import BEND_ROOT, assert_covers, bend_bool, cases_program, caught, plant

import spectramr.config.schemas.target_composition_rules as rules
from spectramr.config.schemas.data import (
    CANONICAL_DATASET_TYPES,
    M4RAW_DATASET_TYPES,
    CoilsConfigSchema,
    DataConfigSchema,
)
from spectramr.data.m4raw.pair_draw import ordered_pair_from_code

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "target_composition" / "model.bend"


def _literal(field, schema=DataConfigSchema) -> list:
    return [a for a in get_args(schema.model_fields[field].annotation) if a is not type(None)]


def _values(field, schema=DataConfigSchema) -> list:
    out = []
    for a in _literal(field, schema):
        out += list(get_args(a)) or [a]
    return out


TARGET_MODES = _values("target_mode")
VAL_MODES = [None, *_values("val_target_mode")]
INPUT_REPS = _values("input_repetition")
N2N = [None, *_values("n2n_pairing")]
COIL_MODES = _values("processing_mode", CoilsConfigSchema)
#: m4raw, its sibling M4Raw types, and one canonical type outside M4Raw.
DATASET_TYPES = [
    "m4raw",
    *sorted(M4RAW_DATASET_TYPES - {"m4raw"}),
    next(d for d in CANONICAL_DATASET_TYPES if d not in M4RAW_DATASET_TYPES),
]
TM = {
    "complex_mean": "ComplexMean",
    "phase_aligned_mean": "PhaseAlignedMean",
    "rep_pair": "RepPair",
    "r2r": "R2R",
    "nullspace_r2r": "NullspaceR2R",
    "same_repetition": "SameRepetition",
}

#: One marker per reason, in the model's route order.
ROUTES = [
    "data.target_mode='rep_pair'",
    "data.val_target_mode='rep_pair'",
    "not honoured: dataset_type=",
    "not honoured: target_mode=",
    "not honoured: the leave-one-out mean",
    "not honoured: n2n_pairing=",
    "not honoured: use_repetitions",
    "not honoured: the cross-contrast",
    "not honoured: coil maps",
    "invalid here: it needs nex_target_exclude_input",
    "invalid here: n2n_pairing=",
    "invalid here: use_repetitions",
    "invalid here: the cross-contrast",
    "invalid here: dataset_type=",
    "invalid here: coils.processing_mode=",
]
FLAGS = ("loo", "reps", "single", "maps")
RAW = list(
    itertools.product(
        TARGET_MODES, VAL_MODES, INPUT_REPS, N2N, DATASET_TYPES, COIL_MODES,
        *([(True, False)] * len(FLAGS)),
    )
)  # fmt: skip


def _facts(raw) -> rules.TargetCompositionFacts:
    tm, vm, rep, n2n, dt, coil, loo, reps, single, maps = raw
    return rules.TargetCompositionFacts(
        target_mode=tm, val_target_mode=vm, input_repetition=rep, n2n_pairing=n2n,
        dataset_type=dt, coil_processing_mode=coil, nex_target_exclude_input=loo,
        use_repetitions=reps, single_contrast=single, has_coil_maps=maps,
    )  # fmt: skip


def _vector(raw) -> tuple:
    """The model's inputs, classified by name from the declared values."""
    tm, vm, rep, n2n, dt, coil, loo, reps, single, maps = raw
    v = "VNone" if vm is None else "AllOtherReps" if vm == rules.ALL_OTHER_REPS else TM[vm]
    c = {"none": "CNone", "flatten": "CFlatten"}.get(coil, "CCombine")
    return (TM[tm], v, rep == "random", loo, n2n is not None, reps, single, maps, dt == "m4raw", c)


def _bend_call(vec) -> str:
    tm, v, rnd, loo, n2n, reps, single, maps, m4, c = vec
    vm = f"M.VMode{{M.{v}{{}}}}" if v in TM.values() else f"M.{v}{{}}"
    flags = ", ".join(bend_bool(b) for b in (rnd, loo, n2n, reps, single, maps, m4))
    return f"M.refusals(M.{tm}{{}}, {vm}, {flags}, M.{c}{{}})"


def _routes(reasons: list[str]) -> tuple[bool, ...]:
    hit = [sum(m in r for r in reasons) for m in ROUTES]
    assert sum(hit) == len(reasons) and max(hit, default=0) <= 1, reasons
    return tuple(bool(h) for h in hit)


def _parse(last: str):
    return json.loads(last.replace("True{}", "true").replace("False{}", "false"))


@pytest.fixture(scope="module")
def bend_routes(bend_cases) -> dict[tuple, tuple[bool, ...]]:
    vectors = sorted({_vector(r) for r in RAW})
    calls = [_bend_call(v) for v in vectors]
    chunks = [
        cases_program(calls[i : i + 1500], returns="List<List<Bool>>")
        for i in range(0, len(calls), 1500)
    ]
    rows = bend_cases("target_composition", chunks, model=MODEL, parse=_parse)
    return {v: tuple(r) for v, r in zip(vectors, rows, strict=True)}


def _mismatches(fn, bend_routes) -> list:
    return [
        (r, got, bend_routes[_vector(r)])
        for r in RAW
        if (got := _routes(fn(_facts(r)))) != bend_routes[_vector(r)]
    ]


def test_python_matches_the_proven_model(bend_routes) -> None:
    bad = _mismatches(rules.target_composition_refusals, bend_routes)
    assert not bad, (len(bad), bad[:3])


def test_cases_cover_every_route(bend_routes) -> None:
    assert set(TM) == set(TARGET_MODES), "a target_mode the model does not name"
    assert rules.ALL_OTHER_REPS in VAL_MODES and {"none", "flatten"} < set(COIL_MODES)
    rows = list(bend_routes.values())
    for i, marker in enumerate(ROUTES):
        assert_covers({r[i] for r in rows}, {True, False}, marker)
    assert_covers({any(r) for r in rows}, {True, False}, "refusal")


def _same_repetition(**kw) -> tuple:
    """The model's route vector for ``same_repetition`` + ``random`` with the given overrides."""
    base = {"v": "VNone", "loo": True, "n2n": False, "reps": True, "single": True, "maps": False,
            "m4": True, "c": "CNone"}  # fmt: skip
    base.update(kw)
    return ("SameRepetition", base["v"], True, base["loo"], base["n2n"], base["reps"],
            base["single"], base["maps"], base["m4"], base["c"])  # fmt: skip


def test_random_same_repetition_is_admitted_and_refused_where_the_rule_says(bend_routes) -> None:
    """Admitted with leave-one-out and all_other_reps; refused for n2n, one repetition, cross-contrast."""
    none = (False,) * len(ROUTES)
    assert bend_routes[_same_repetition()] == none
    assert bend_routes[_same_repetition(v="AllOtherReps")] == none
    for key, value, route in (("n2n", True, 5), ("reps", False, 6), ("single", False, 7),
                              ("maps", True, 8), ("m4", False, 2)):  # fmt: skip
        row = bend_routes[_same_repetition(**{key: value})]
        assert [i for i, hit in enumerate(row) if hit] == [route], (key, row)
    # The cross-contrast refusal is not a same_repetition special case: it also names a
    # cross-contrast arm that is otherwise well formed.
    assert _routes(
        rules.target_composition_refusals(
            rules.TargetCompositionFacts(
                target_mode="same_repetition", input_repetition="random",
                nex_target_exclude_input=True, single_contrast=False,
            )
        )
    ) == bend_routes[_same_repetition(single=False)]


# Both functions append the same use_repetitions reason: the next line tells them apart.
_REPS = 'reasons.append("use_repetitions=False loads repetition 0 only")'
_SERVES = '\n    if not f.single_contrast:\n        reasons.append("the cross-contrast route serves'
_PUBLISHES = (
    '\n    if not f.single_contrast:\n        reasons.append("the cross-contrast route publishes'
)
_STACK_N2N = 'if f.target_mode in ("rep_pair", "same_repetition") and f.n2n_pairing is not None:'
_RULE_MUTANTS = {
    "rep_pair_loo": ('if mode == "rep_pair" and not facts.nex_target_exclude_input:', 'if False:'),
    "random_dataset": ("!r} has one acquisition per slice\")", "!r} has one acquisition per slice\") if False else None"),
    "random_modes": ("if f.target_mode not in RANDOM_INPUT_TARGET_MODES:", "if False:"),
    "random_mean_loo": ('if f.target_mode == "phase_aligned_mean" and f.nex_target_exclude_input:', "if False:"),
    "random_pair_n2n": (_STACK_N2N, "if False:"),
    "random_same_repetition_n2n": (_STACK_N2N, 'if f.target_mode == "rep_pair" and f.n2n_pairing is not None:'),
    "random_same_repetition_not_a_random_mode": (
        '{"phase_aligned_mean", "rep_pair", "same_repetition"}', '{"phase_aligned_mean", "rep_pair"}'
    ),
    "random_same_repetition_with_loo": (
        'if f.target_mode == "phase_aligned_mean" and f.nex_target_exclude_input:',
        'if f.target_mode in ("phase_aligned_mean", "same_repetition") and f.nex_target_exclude_input:',
    ),
    "aor_admitted_for_same_repetition": (
        "if facts.val_target_mode == ALL_OTHER_REPS:",
        'if facts.val_target_mode == ALL_OTHER_REPS and facts.target_mode != "same_repetition":',
    ),
    "random_maps": ("if f.has_coil_maps:", "if False:"),
    "aor_loo": ("    if not f.nex_target_exclude_input:\n", "    if False:\n"),
    "aor_coil": ('if f.coil_processing_mode not in ("none", "flatten"):', 'if f.coil_processing_mode not in ("none",):'),
    "aor_skipped": ("if facts.val_target_mode == ALL_OTHER_REPS:", "if False:"),
    "val_rep_pair_loo": ('        ("val_target_mode", facts.val_target_mode),\n', ""),
    "random_reps": (_REPS + _SERVES, "None" + _SERVES[_SERVES.index("\n"):]),
    "random_single": ('reasons.append("the cross-contrast route serves repetition 0 of each contrast")', "None"),
    "aor_n2n": ('reasons.append(f"n2n_pairing={f.n2n_pairing!r} is a training-only repetition stack")', "None"),
    "aor_reps": (_REPS + _PUBLISHES, "None" + _PUBLISHES[_PUBLISHES.index("\n"):]),
    "aor_single": ('reasons.append("the cross-contrast route publishes no target_alt")', "None"),
    "aor_dataset": ('reasons.append(f"dataset_type={f.dataset_type!r} has no repetitions")', "None"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_RULE_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_routes) -> None:
    mutant = plant(rules, *_RULE_MUTANTS[name], "target_composition_refusals")
    assert any(_routes(mutant(_facts(r))) != bend_routes[_vector(r)] for r in RAW)


# --- the pair code ------------------------------------------------------------------

CODES = [(n, u) for n in range(1, 5) for u in range(n * (n - 1) + 3)]


def _py_pair(case, fn=ordered_pair_from_code):
    try:
        return list(fn(*case))
    except ValueError:
        return None


@pytest.fixture(scope="module")
def bend_pairs(bend_cases) -> list:
    out = "def out(p: M.Drawing) -> List<Nat>:\n  match p:\n    case M.Ordered{k, j}:\n      [k, j]\n    case M.NoPair{}:\n      []\n"
    calls = [f"out(M.pair({n}n, {u}n))" for n, u in CODES]
    rows = bend_cases(
        "target_pairs",
        cases_program(calls, defs=out, returns="List<List<Nat>>"),
        model=MODEL,
        parse=lambda s: json.loads(s.replace("n", "")),
    )
    return [r or None for r in rows]


def test_pair_code_matches_the_proven_model(bend_pairs) -> None:
    assert [_py_pair(c) for c in CODES] == bend_pairs
    assert_covers({p is None for p in bend_pairs}, {True, False}, "pair code")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("r + (r >= k)", "r + (r > k)"),
        ("if not 0 <= u < n * (n - 1):", "if not 0 <= u <= n * (n - 1):"),
    ],
    ids=["off_by_one", "range"],
)
def test_planted_pair_mutation_is_caught(old, new, bend_pairs) -> None:
    import spectramr.data.m4raw.pair_draw as draw

    mutant = plant(draw, old, new, "ordered_pair_from_code")
    assert caught(lambda c: _py_pair(c, mutant), zip(CODES, bend_pairs, strict=True))
