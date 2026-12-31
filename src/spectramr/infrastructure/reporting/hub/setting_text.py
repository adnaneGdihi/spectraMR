"""Config settings as a reader would write them, instead of the JSON they are stored as.

Display only: which settings differ, and which baseline an arm is read against, are decided
in :mod:`.design` on the raw values.
"""

from __future__ import annotations

import json

UNSET = "not set"


def setting_label(key: str) -> str:
    """``data.r2r_split_angle_deg`` -> ``r2r split angle deg``; the full key is the tooltip."""
    return key.rsplit(".", 1)[-1].replace("_", " ")


def _parse(value: object) -> object:
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:  # text that only looks like JSON
            return value
    return value


def _scalar(value: object) -> str:
    if value is None or value == "":
        return UNSET
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, dict):
        return ", ".join(f"{setting_label(k)} {_scalar(v)}" for k, v in value.items()) or "none"
    if isinstance(value, list):
        return ", ".join(_scalar(v) for v in value) or "none"
    return str(value)


def _entries(value: object) -> list[tuple[str, dict]] | None:
    """``(name, options)`` of a component list such as the transforms; None for anything else."""
    if not isinstance(value, list) or not all(isinstance(v, dict) and "name" in v for v in value):
        return None
    return [
        (str(v["name"]), v.get("kwargs") or {k: x for k, x in v.items() if k != "name"})
        for v in value
    ]


def setting_text(value: object) -> str:
    """One setting on its own: component lists as names, everything else as a short value."""
    parsed = _parse(value)
    entries = _entries(parsed)
    if entries is None:
        return _scalar(parsed)
    return ", ".join(setting_label(name) for name, _ in entries) or "none"


def _options(options: dict) -> str:
    return f" ({_scalar(options)})" if options else ""


def change_text(value: object, baseline: object) -> str:
    """How ``value`` departs from ``baseline``; component lists show only what changed."""
    mine, theirs = _entries(_parse(value)), _entries(_parse(baseline))
    if mine is None or theirs is None:
        return setting_text(value)
    names = [n for n, _ in mine] + [n for n, _ in theirs]
    if any([n for n, _ in side].count(name) > 1 for side in (mine, theirs) for name in names):
        return setting_text(value)  # a repeated component has no single counterpart
    a, b = dict(mine), dict(theirs)
    parts = [f"+ {setting_label(n)}{_options(o)}" for n, o in mine if n not in b]
    parts += [f"\u2212 {setting_label(n)}" for n, _ in theirs if n not in a]
    for name, options in mine:
        before = b.get(name)
        if before is None or before == options:
            continue
        keys = [k for k in {**before, **options} if before.get(k) != options.get(k)]
        moved = (
            f"{setting_label(k)} {_scalar(before.get(k))} → {_scalar(options.get(k))}" for k in keys
        )
        parts.append(f"{setting_label(name)}: {', '.join(moved)}")
    return "; ".join(parts) or "same components, new order"
