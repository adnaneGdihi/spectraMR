"""Cases, the Python observation and the Bend program for the config-rename gate.

A case is one retired key in one mount's mapping: every record of the live ``RENAMES`` and
``REMOVALS`` tables (plus an injected fixture table for the negating route, which no live
record uses), with the canonical path in each state the fold can meet. The production
builders ``reject_renamed_keys`` and ``fold_renamed_keys`` run on a plain dict, and the
outcome is read back off the returned mapping or the raised message.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any

from spectramr.config.schemas.removals import REMOVALS
from spectramr.config.schemas.renames import (
    _DRAINED,
    RENAMES,
    ROOT,
    RenameRecord,
    fold_renamed_keys,
    reject_renamed_keys,
)

DECOY = "zz_decoy_unrecorded"
OTHER = "zz_other_value"
CANONS = ("CAbsent", "CEqual", "CDiffer", "CNotBlock")
#: The result codes the Bend side prints.
CODES = {"Untouched": 0, "KRetired": 10, "KNotBool": 11, "KNotBlock": 12, "KDisagree": 13,
         "Folded": 20, "FoldedNegated": 21, "Dropped": 30}  # fmt: skip
MANGLED = 99
FIXTURE: dict[str, RenameRecord] = {
    r.legacy: r
    for r in (
        RenameRecord("demo.old_name", "demo.sub.new_name", "2026-01-01", "x", posture="fold"),
        RenameRecord("demo.top", "demo.moved", "2026-01-01", "x", posture="fold"),
        RenameRecord("demo.disable_it", "demo.sub.enable_it", "2026-01-01", "x",
                     value_transform="negate", posture="fold"),
        RenameRecord("demo.gone", "demo.sub.here", "2026-01-01", "x", posture="raise"),
    )
}  # fmt: skip


@dataclass(frozen=True)
class Case:
    rec: Any
    table: dict | None  # None: the live tables; else an injected rename table
    cls: str  # Retired | Staged | NoRec
    present: bool
    value: Any
    canon: str
    data: dict
    parts: tuple[str, ...]

    @property
    def mount(self) -> str:
        return self.rec.mount_path

    @property
    def negate(self) -> bool:
        return getattr(self.rec, "value_transform", "identity") == "negate"

    @property
    def facts(self) -> tuple:
        drained = self.table is None and self.rec.legacy in _DRAINED
        return (self.present, drained, self.cls, self.negate,
                isinstance(self.value, bool), self.canon)  # fmt: skip


def _nest(parts: tuple[str, ...], leaf: Any, intermediate: Any = None) -> dict:
    """``{parts[0]: {parts[1]: ... leaf}}``; ``intermediate`` replaces the first step's block."""
    if len(parts) == 1:
        return {parts[0]: leaf}
    if intermediate is not None:
        return {parts[0]: intermediate}
    return {parts[0]: _nest(parts[1:], leaf)}


def _written(rec: Any, value: Any) -> Any:
    negate = getattr(rec, "value_transform", "identity") == "negate"
    return (not value) if negate and isinstance(value, bool) else value


def _values(rec: Any) -> list[Any]:
    negate = getattr(rec, "value_transform", "identity") == "negate"
    return [True, False, "v"] if negate else ["v", True]


def _case(rec, table, cls, present, value, canon, extra, parts) -> Case:
    data = {DECOY: 1, **extra}
    if present:
        data[rec.legacy_key] = value
    return Case(rec, table, cls, present, value, canon, data, parts)


def record_cases(rec: Any, table: dict | None = None) -> list[Case]:
    """Every case one record contributes: the key absent, and each state of its target."""
    if getattr(rec, "posture", "raise") == "raise":
        cls = "Retired"
        return [_case(rec, table, cls, True, v, "CAbsent", {}, ()) for v in ("v", True)] + [
            _case(rec, table, cls, False, "v", "CAbsent", {}, ())
        ]
    depth = 0 if rec.mount_path == ROOT else len(rec.mount_path.split("."))
    parts = tuple(rec.canonical.split(".")[depth:])
    assert parts[0] != rec.legacy_key, f"{rec.legacy}: the legacy leaf names its destination"
    out = [_case(rec, table, "Staged", False, "v", "CAbsent", {}, parts)]
    for v in _values(rec):
        w = _written(rec, v)
        states = {
            "CAbsent": {},
            "CEqual": _nest(parts, w),
            "CDiffer": _nest(parts, OTHER),
        }
        if len(parts) > 1:
            states["CNotBlock"] = _nest(parts, None, intermediate=5)
        for canon, extra in states.items():
            out.append(_case(rec, table, "Staged", True, v, canon, extra, parts))
        if len(parts) > 1:  # a block holding only a sibling, and one holding null
            out.append(_case(rec, table, "Staged", True, v, "CAbsent",
                             {parts[0]: {"zz_sibling": 1}}, parts))  # fmt: skip
            out.append(_case(rec, table, "Staged", True, v, "CAbsent", {parts[0]: None}, parts))
    return out


def unknown_cases(mounts: set[str]) -> list[Case]:
    return [
        Case(_Mounted(m), None, "NoRec", True, v, "CAbsent", {DECOY: 1, "zz_unknown": v}, ())
        for m in sorted(mounts)
        for v in ("v", True)
    ]


@dataclass(frozen=True)
class _Mounted:
    mount_path: str
    legacy_key: str = "zz_unknown"
    legacy: str = "zz_unknown"


def all_cases() -> list[Case]:
    out: list[Case] = []
    for rec in [*RENAMES.values(), *REMOVALS.values()]:
        out += record_cases(rec)
    for rec in FIXTURE.values():
        out += record_cases(rec, FIXTURE)
    out += unknown_cases({c.mount for c in out if c.table is None})
    return out


def live_builders(case: Case):
    """The two production validators of the case's mount."""
    removals = None if case.table is None else {}
    return (
        reject_renamed_keys(case.mount, case.table, removals),
        fold_renamed_keys(case.mount, case.table),
    )


def _leaf(data: dict, parts: tuple[str, ...]) -> Any:
    node: Any = data
    for part in parts:
        node = node[part]
    return node


def _put(data: dict, parts: tuple[str, ...], leaf: Any) -> dict:
    """``data`` with ``leaf`` at ``parts``, creating (or replacing a null with) blocks."""
    out = dict(data)
    if len(parts) == 1:
        out[parts[0]] = leaf
    else:
        inner = out.get(parts[0])
        out[parts[0]] = _put(inner if isinstance(inner, dict) else {}, parts[1:], leaf)
    return out


def classify(case: Case, before: dict, out: dict) -> int:
    key = case.rec.legacy_key
    if out == before:
        return CODES["Untouched"]
    minus = {k: v for k, v in before.items() if k != key}
    if key in out:
        return MANGLED
    if out == minus:
        return CODES["Dropped"]
    if not case.parts:
        return MANGLED  # a retired key must refuse, never move
    try:
        leaf = _leaf(out, case.parts)
    except (KeyError, TypeError):
        return MANGLED
    if out != _put(minus, case.parts, leaf):
        return MANGLED  # something besides the legacy key and the leaf changed
    if leaf == case.value:
        return CODES["Folded"]
    if case.negate and isinstance(case.value, bool) and leaf == (not case.value):
        return CODES["FoldedNegated"]
    return MANGLED


def refusal(case: Case, message: str) -> int:
    legacy = case.rec.legacy
    if message.startswith(f"`{legacy}` was "):
        return CODES["KRetired"]
    if "cannot fold" in message:
        return CODES["KNotBlock"]
    if "inverts to" in message:
        return CODES["KNotBool"]
    if message.startswith(f"`{legacy}`="):
        return CODES["KDisagree"]
    return MANGLED


def observe(case: Case, builders=live_builders) -> int:
    reject, fold = builders(case)
    before = copy.deepcopy(case.data)
    try:
        out = fold(None, reject(None, case.data))
    except ValueError as err:
        return refusal(case, str(err))
    except Exception:  # a mutant that crashes disagrees too
        return MANGLED
    if case.data != before:
        return MANGLED  # the caller's mapping was mutated
    return classify(case, before, out)


def bend_program_calls(facts: list[tuple]) -> list[str]:
    def b(x: bool) -> str:
        return "True{}" if x else "False{}"

    return [
        f"code(M.decide({b(p)}, {b(d)}, M.{c}{{}}, {b(n)}, {b(i)}, M.{k}{{}}))"
        for p, d, c, n, i, k in facts
    ]


DEFS = (
    "def why(k: M.Why) -> U32:\n  match k:\n"
    "    case M.KRetired{}:\n      10\n    case M.KNotBool{}:\n      11\n"
    "    case M.KNotBlock{}:\n      12\n    case M.KDisagree{}:\n      13\n\n"
    "def neg(n: Bool) -> U32:\n  match n:\n    case True{}:\n      21\n    case False{}:\n      20\n\n"
    "def code(o: M.Out) -> U32:\n  match o:\n    case M.Untouched{}:\n      0\n"
    "    case M.Refused{+k}:\n      why(k)\n    case M.Folded{+n}:\n      neg(n)\n"
    "    case M.Dropped{}:\n      30\n\n"
)


def second_pass(case: Case, builders=live_builders) -> int:
    """The outcome of running the validators again on what the first run returned."""
    reject, fold = builders(case)
    try:
        once = fold(None, reject(None, copy.deepcopy(case.data)))
    except ValueError:
        return observe(case, builders)  # nothing was returned; the same input refuses again
    except Exception:  # a mutant that crashes disagrees too
        return MANGLED
    return observe(replace(case, data=once), builders)


def second_facts(f: tuple) -> str:
    """The Bend call of the second pass: the model run again on the survival of the first."""
    p, d, c, n, i, k = f

    def b(x: bool) -> str:
        return "True{}" if x else "False{}"

    first = f"M.decide({b(p)}, {b(d)}, M.{c}{{}}, {b(n)}, {b(i)}, M.{k}{{}})"
    return f"code(M.decide(M.survives({first}), {b(d)}, M.{c}{{}}, {b(n)}, {b(i)}, M.{k}{{}}))"
