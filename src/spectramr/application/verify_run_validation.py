"""The validation rows of ``spectramr verify-run``: declared metrics and held-out levels.

Compared with the metric keys of the first validation pass the step-0 trace records.
A pass that has not run leaves every row ``unverified``; an empty one fails them.
"""

from __future__ import annotations

import re
from typing import Any

from spectramr.application.verify_run_checks import (
    ABSENT,
    Facts,
    Row,
    RunArtifactError,
    Status,
)

__all__ = ["validation_rows"]


def _metric_rows(facts: Facts, validation: dict[str, Any]) -> list[Row]:
    from spectramr.infrastructure.training.held_out_pass import (
        _DERIVED_PREFIXES,
        describes_the_pass,
    )

    selected, source = facts.get("metrics_selected")
    if selected is ABSENT or selected is None:
        why = source if selected is ABSENT else "metric selection raised for this config"
        return [Row("metric", "*", None, None, Status.UNVERIFIED, source, why)]
    status = validation.get("status")
    if status == "not_run":
        return [
            Row("metric", m, m, None, Status.UNVERIFIED, source, "no validation pass yet")
            for m in selected
        ]
    keys = [str(k) for k in validation.get("metric_keys") or ()]
    bare = {k.split("/", 1)[0].lower(): k for k in keys}
    rows, used = [], set()
    for m in selected:
        hit = [bare[c] for c in (m.lower(), f"val_{m.lower()}") if c in bare]
        used.update(hit)
        rows.append(
            Row(
                "metric",
                m,
                m,
                hit or None,
                Status.PASS if hit else Status.FAIL,
                source,
                None if hit else "declared, absent from the first validation",
            )
        )
    extra = [
        k
        for k in keys
        if k not in used
        and not describes_the_pass(k)
        and not k.startswith(_DERIVED_PREFIXES)
        and "_heldout_" not in k
        and "_valtwin_x" not in k
        and not k.startswith("val_ood_")
        and "loss" not in k
    ]
    if extra:
        rows.append(
            Row("metric", "extra", None, extra, Status.INFO, "trace", "computed, not declared")
        )
    return rows


#: Kind -> the label its columns are reported under.
_LABELS = {
    "severity": "heldout_x",
    "acceleration": "heldout_r",
    "validation_twin": "valtwin_x",
    "ood_acceleration": "val_ood",
}
_OOD_PATTERN = r"^val_ood_(?P<lvl>[0-9.e+-]+?)x_"


def _key_pattern(kind: str, entry: Any) -> str:
    """Regex of a kind's column keys, from the plan's ``metric_key`` (the one owner)."""
    from spectramr.config.schemas.enums import HeldOutLevelKind
    from spectramr.infrastructure.training.utils.held_out_severity import HELD_OUT_KEY_TEMPLATES

    if kind == "ood_acceleration":
        return _OOD_PATTERN
    template = entry.get("metric_key") if isinstance(entry, dict) else None
    template = template or HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind(kind)]
    head, sep, tail = template.partition("<m>")
    parts = re.split(r"<[sR]>", tail)
    if not sep or len(parts) != 2:
        raise RunArtifactError(f"held-out metric_key {template!r} needs <m> and one <s> or <R>")
    lvl = r"(?P<lvl>[0-9.e+-]+?)"
    return f"^{re.escape(head)}.+?{re.escape(parts[0])}{lvl}{re.escape(parts[1])}(?:/|$)"


def _declared_levels(provenance: dict[str, Any]) -> dict[str, list[str]]:
    from spectramr.config.schemas.enums import HeldOutLevelKind

    declared: dict[str, list[str]] = {}
    for kind, entry in (provenance.get("held_out_eval") or {}).items():
        if isinstance(entry, dict) and "levels" in entry:
            try:
                kind = HeldOutLevelKind(kind).value
            except ValueError as exc:
                raise RunArtifactError(f"unknown held-out kind {kind!r} in provenance") from exc
            declared[kind] = [f"{float(x):g}" for x in entry["levels"]]
    # The twin strategies' OOD readout (ood_acceleration_readout.py) is recorded with the twin.
    ood = (provenance.get("digital_twin") or {}).get("ood_accelerations") or ()
    if ood:
        declared["ood_acceleration"] = [f"{float(r['nominal']):g}" for r in ood]
    return declared


def _held_out_rows(provenance: Any, validation: dict[str, Any]) -> list[Row]:
    if provenance is None:
        return [Row("held_out", "*", None, None, Status.UNVERIFIED, "-", "no provenance.json")]
    declared = _declared_levels(provenance)
    plan = provenance.get("held_out_eval") or {}
    keys = [str(k) for k in validation.get("metric_keys") or ()]
    seen = {}
    for kind in _LABELS:
        pattern = _key_pattern(kind, plan.get(kind))
        seen[kind] = {
            f"{float(m.group('lvl')):g}" for k in keys if (m := re.search(pattern, k))
        }
    not_run = validation.get("status") == "not_run"
    rows = []
    for kind, levels in declared.items():
        for lvl in levels:
            hit = lvl in seen[kind]
            if not_run:
                status, why = Status.UNVERIFIED, "no validation pass yet"
            else:
                status = Status.PASS if hit else Status.FAIL
                why = None if hit else "declared level has no metric key"
            rows.append(
                Row(
                    "held_out",
                    f"{kind} x{lvl}",
                    lvl,
                    lvl if hit else None,
                    status,
                    "provenance",
                    why,
                )
            )
    for kind, levels in seen.items():
        allowed = set(declared.get(kind, ()))
        if kind == "ood_acceleration":  # the cascade's own columns score the rungs it holds
            allowed |= set(declared.get("acceleration", ()))
        for lvl in sorted(levels - allowed):
            rows.append(
                Row(
                    "held_out",
                    f"{_LABELS[kind]} x{lvl}",
                    None,
                    lvl,
                    Status.FAIL,
                    "trace",
                    "added: level scored but not declared",
                )
            )
    return rows


def validation_rows(facts: Facts, validation: dict[str, Any], provenance: Any) -> list[Row]:
    """Rows for the declared metrics and the declared held-out levels."""
    return [*_metric_rows(facts, validation), *_held_out_rows(provenance, validation)]
