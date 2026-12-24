"""The pure check: build with a knob at a sentinel, report every way the build disagrees."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from tests.contracts.loader_knobs.harness import Built
from tests.contracts.loader_knobs.knob_specs import KNOBS, Knob

Violation = tuple[str, str, str]  # (knob name, route, kind: applied | validated | stamped)
Build = Callable[..., Built]
HERE = Path(__file__).parent


def _norm(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _dig(record: dict, path: Any) -> Any:
    if callable(path):
        return path(record)
    for key in path:
        record = record[key]
    return record


def _build(build: Build, knob: Knob, value: Any) -> Built:
    overrides = {knob.yaml_path: value, **knob.extra}
    return build(overrides, route=knob.route, **knob.build_kw)


def _leaf(knob: Knob) -> str:
    return knob.yaml_path.rsplit(".", 1)[-1]


def check_knob(build: Build, knob: Knob) -> list[Violation]:
    """Violations for one knob; a harness crash propagates rather than counting as a raise."""
    found: list[Violation] = []
    tag = (knob.name, knob.route)
    built = _build(build, knob, knob.sentinel)
    if _norm(built.observed.get(knob.observe)) != _norm(knob.expected):
        found.append((*tag, "applied"))
    try:
        stamped = None if knob.stamp is None else _norm(_dig(built.provenance, knob.stamp))
    except (KeyError, TypeError):
        stamped = None
    if stamped is None or stamped != _norm(knob.stamped_value):
        found.append((*tag, "stamped"))
    for bad in knob.invalid:
        try:
            _build(build, knob, bad)
        except Exception as exc:  # any refusal counts, if it names the knob
            if _leaf(knob) in str(exc):
                continue
        found.append((*tag, "validated"))
        break
    return found


def check(build: Build, knobs: Iterable[Knob] = KNOBS) -> list[Violation]:
    return [v for knob in knobs for v in check_knob(build, knob)]


def known_unread() -> dict[Violation, dict]:
    entries = json.loads((HERE / "_known_unread.json").read_text())["known_unread"]
    return {(e["knob"], e["route"], e["kind"]): e for e in entries}
