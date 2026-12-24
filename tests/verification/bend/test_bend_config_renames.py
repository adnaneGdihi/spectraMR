"""The retire-and-fold decision matches the proven declare/config_renames model on every case.

The live ``RENAMES`` and ``REMOVALS`` tables supply the keys, their postures and the drained
set; ``reject_renamed_keys`` and ``fold_renamed_keys`` run on plain dicts, and each outcome is
compared with the model's. One planted Python mutant per route must disagree.
"""

from __future__ import annotations

import copy
from collections import Counter

import config_renames_harness as h
import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, cases_program, plant

from spectramr.config.schemas import renames
from spectramr.config.schemas.removals import REMOVALS
from spectramr.config.schemas.renames import _DRAINED, RENAMES

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "config_renames" / "model.bend"


@pytest.fixture(scope="module")
def cases() -> list[h.Case]:
    return h.all_cases()


@pytest.fixture(scope="module")
def bend_side(cases, bend_cases) -> dict[tuple, int]:
    unique = sorted({c.facts for c in cases}, key=repr)
    calls = h.bend_program_calls(unique)
    got = bend_cases("config_renames", cases_program(calls, defs=h.DEFS), model=MODEL)
    return dict(zip(unique, got, strict=True))


@pytest.fixture(scope="module")
def second_side(cases, bend_cases) -> dict[tuple, int]:
    unique = sorted({c.facts for c in cases if c.present}, key=repr)
    got = bend_cases(
        "config_renames_second",
        cases_program([h.second_facts(f) for f in unique], defs=h.DEFS),
        model=MODEL,
    )
    return dict(zip(unique, got, strict=True))


def _second(cases, second_side) -> list[int]:
    return [second_side[c.facts] for c in cases if c.present]


def test_a_second_pass_matches_the_model_run_again(cases, second_side) -> None:
    live = [c for c in cases if c.present]
    assert_agrees(live, h.second_pass, _second(cases, second_side))
    assert {second_side[f] for f in second_side} <= {0, 10, 11, 12, 13}, "a second pass moves a key"


def _bend(cases, bend_side) -> list[int]:
    return [bend_side[c.facts] for c in cases]


def test_python_matches_the_proven_model(cases, bend_side) -> None:
    assert_agrees(cases, h.observe, _bend(cases, bend_side))


def test_cases_cover_every_route(cases, bend_side) -> None:
    seen = _bend(cases, bend_side)
    assert_covers(seen, h.CODES.values(), "outcome")
    by_class = {(c.cls, o) for c, o in zip(cases, seen, strict=True)}
    assert {("Retired", 10), ("Retired", 0), ("Staged", 20), ("Staged", 21), ("Staged", 30),
            ("Staged", 13), ("Staged", 12), ("Staged", 11), ("Staged", 0), ("NoRec", 0)} <= by_class  # fmt: skip
    assert len(cases) >= 1000


def test_every_live_record_is_classified_and_exercised(cases, bend_side) -> None:
    postures = Counter(r.posture for r in RENAMES.values())
    assert set(postures) == {"raise", "fold"}
    live = {c.rec.legacy for c in cases if c.table is None and c.cls != "NoRec"}
    assert live == {*RENAMES, *REMOVALS}
    assert {d for d in _DRAINED if d in RENAMES} <= {
        r.legacy for r in RENAMES.values() if r.posture == "raise"
    }
    assert all(c.facts[1] for c in cases if c.table is None and c.rec.legacy in _DRAINED)


def test_a_second_pass_returns_the_first_result(cases) -> None:
    for case in cases:
        reject, fold = h.live_builders(case)
        try:
            once = fold(None, reject(None, copy.deepcopy(case.data)))
        except ValueError:
            continue
        assert fold(None, reject(None, copy.deepcopy(once))) == once, case.rec.legacy


def _fold(old: str, new: str):
    mutant = plant(renames, old, new, "fold_renamed_keys")
    return lambda c: (h.live_builders(c)[0], mutant(c.mount, c.table))


def _reject(old: str, new: str):
    mutant = plant(renames, old, new, "reject_renamed_keys")
    return lambda c: (
        mutant(c.mount, c.table, {} if c.table is not None else None),
        h.live_builders(c)[1],
    )


def _drained_fold():
    table = plant(
        renames, 'posture="raise" if legacy in _DRAINED else "fold",', 'posture="fold",', "RENAMES"
    )
    return lambda c: (
        renames.reject_renamed_keys(c.mount, c.table or table, {} if c.table else REMOVALS),
        renames.fold_renamed_keys(c.mount, c.table or table),
    )


_DIFFER = "            if leaf in cursor and cursor[leaf] != value:\n"
MUTANTS = {
    "fold_overwrites_a_differing_canonical": lambda: _fold(_DIFFER, "            if False:\n"),
    "fold_drops_the_legacy_on_disagreement": lambda: _fold(
        _DIFFER, _DIFFER + "                continue\n            if False:\n"
    ),
    "raise_record_passes_through": lambda: _reject("        if hits:\n", "        if False:\n"),
    "unknown_key_is_refused": lambda: _reject(
        "hits = [retired[k] for k in data if k in retired]",
        "hits = [next(iter(retired.values())) for k in data]",
    ),
    "negation_not_applied": lambda: _fold(
        "                value = not value\n", "                pass\n"
    ),
    "negation_on_every_record": lambda: _fold('if rec.value_transform == "negate":', "if True:"),
    "negation_accepts_a_non_bool": lambda: _fold("if not isinstance(value, bool):", "if False:"),
    "non_block_is_overwritten": lambda: _fold(
        "                elif isinstance(existing, dict):", "                elif True:"
    ),
    "fold_keeps_the_legacy_key": lambda: _fold("value = out.pop(key)", "value = out[key]"),
    "drained_record_still_folds": _drained_fold,
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name, cases, bend_side, second_side) -> None:
    builders = MUTANTS[name]()
    got = [h.observe(c, builders) for c in cases]
    again = [h.second_pass(c, builders) for c in cases if c.present]
    caught = got != _bend(cases, bend_side) or again != _second(cases, second_side)
    assert caught, f"{name} agrees with the proven model"


def test_no_two_records_share_a_mount_and_a_leaf() -> None:
    """Records filed under one mount and leaf name would shadow each other's refusal message."""
    keys = Counter((r.mount_path, r.legacy_key) for r in [*RENAMES.values(), *REMOVALS.values()])
    assert [k for k, n in keys.items() if n > 1] == []


def test_every_raise_record_is_mounted_where_its_leaf_sits() -> None:
    """The harness files each key under its record's mount, so that mount is the leaf's own block."""
    off = [
        r.legacy
        for r in RENAMES.values()
        if r.posture == "raise" and r.mount_path != r.legacy.rpartition(".")[0]
    ]
    assert off == []
