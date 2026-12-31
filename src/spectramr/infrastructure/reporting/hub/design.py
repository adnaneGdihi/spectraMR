"""What a campaign set out to test: its description, its arms and the knobs they vary.

The arm diff compares each run's ``resolved_config.json`` with the others in its campaign.
Each run's own folder name is replaced by a placeholder first, so per-arm output paths do
not read as a design choice. Schema keys absent from some runs come from another code version or
an unset block and are counted, not shown; inside a ``kwargs`` mapping an absent key is unset.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from spectramr.infrastructure.reporting.comparison.arms import short_labels

from .discover import campaigns, read_json
from .setting_text import change_text, setting_label, setting_text

# Mirrors, free text and bookkeeping that differ between arms without being a factor.
_NOT_A_FACTOR = re.compile(
    r"^(_|metadata\.|logging\.|provenance\.)|(output_dir|method_name|run_name|experiment_name)$"
)
# A kwargs mapping holds only what an arm writes, so an absent key there is a setting left unset.
_FREE_FORM = re.compile(r"(^|[._])kwargs\.")
_GROUPS = ("model", "losses", "undersampling", "physics", "data", "optimization", "training")
_ARM_TEXT = ("description", "hypothesis", "expected_outcome")
MAX_VALUE = 120


def flatten(d: object, prefix: str = "") -> dict[str, object]:
    """Dotted keys to leaf values; lists and empty mappings become compact JSON strings."""
    if isinstance(d, dict) and d:
        out: dict[str, object] = {}
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
        return out
    if isinstance(d, (list, dict)):
        d = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return {prefix[:-1]: d}


def _value(v: object, arm: str) -> object:
    if isinstance(v, str):
        v = v.replace(arm, "<arm>")
        return v if len(v) <= MAX_VALUE else v[: MAX_VALUE - 1] + "…"
    return v


def arm_diff(configs: dict[str, tuple[str, dict]]) -> tuple[list[str], dict[str, dict], int]:
    """``configs``: run id -> (arm folder name, resolved config).

    Returns the varied keys, each run's values for them, and how many keys were dropped as
    schema drift.
    """
    flat = {
        rid: {k: _value(v, arm) for k, v in flatten(cfg).items() if not _NOT_A_FACTOR.search(k)}
        for rid, (arm, cfg) in configs.items()
    }
    if len(flat) < 2:
        return [], {rid: {} for rid in flat}, 0
    keys = sorted(set().union(*flat.values()))
    varied, drift = [], 0
    for k in keys:
        if not _FREE_FORM.search(k) and not all(k in f for f in flat.values()):
            drift += 1
            continue
        if len({json.dumps(f.get(k), sort_keys=True, default=str) for f in flat.values()}) > 1:
            varied.append(k)
    return varied, {rid: {k: f.get(k) for k in varied} for rid, f in flat.items()}, drift


def by_interest(varied: list[str], values: dict[str, dict]) -> list[str]:
    """Settings in reading order: model first, bookkeeping last, the most varied first in each."""

    def key(k: str) -> tuple[int, int, str]:
        group = k.split(".")[0]
        counts = Counter(json.dumps(v.get(k), default=str) for v in values.values())
        rank = _GROUPS.index(group) if group in _GROUPS else len(_GROUPS)
        return rank, counts.most_common(1)[0][1], k

    return sorted(varied, key=key)


def _arm_names(entry: dict) -> set[str]:
    """The names a state entry may go by: its output folder (the run folder) and its short name."""
    return {n for n in (Path(entry.get("output_dir") or "").name, entry.get("name", "")) if n}


def _roles(state: dict, runs: list[dict]) -> dict[str, str]:
    """Run id -> role; the output folder matches exactly, the short name as a substring."""
    out: dict[str, str] = {}
    entries = [
        (e.get("role"), _arm_names(e)) for e in state.get("experiments", []) if e.get("role")
    ]
    for exact in (True, False):
        for role, names in entries:
            for r in runs:
                hit = r["name"] in names if exact else any(n in r["name"] for n in names)
                if hit and r["id"] not in out:
                    out[r["id"]] = role
    return out


def reference(
    values: dict[str, dict], baselines: list[str], cells: dict[str, tuple] | None = None
) -> dict[str, str]:
    """Run id -> its own baseline: same acquisition cell first, then fewest differing settings.

    A baseline is its own reference.

    A campaign may hold one baseline per cell (one per R and pattern, say); comparing every
    arm with the first one would report the cell itself as the difference. ``cells`` maps a
    run to its declared (R, pattern), which is read apart from the config diff because both
    sit inside a transform list that differs between methods at every R.
    """
    cells = cells or {}
    bases = [b for b in baselines if b in values]
    if not bases:
        return {}

    def distance(rid: str, b: str) -> int:
        mine, theirs = values[rid], values[b]
        keys = mine.keys() | theirs.keys()
        return sum(
            json.dumps(mine.get(k), default=str) != json.dumps(theirs.get(k), default=str)
            for k in keys
        )

    def key(rid: str, b: str) -> tuple[int, int, int]:
        return (cells.get(rid) != cells.get(b), distance(rid, b), bases.index(b))

    return {
        rid: rid if rid in bases else min(bases, key=lambda b: key(rid, b)) for rid in values
    }


def shown_settings(
    configs: dict[str, tuple[str, dict]], varied: list[str], ref: dict[str, str]
) -> dict[str, dict[str, str]]:
    """Run id -> varied key -> its text: the value, or for an arm its change from its baseline."""
    flat = {rid: flatten(cfg) for rid, (_arm, cfg) in configs.items()}
    out: dict[str, dict[str, str]] = {}
    for rid, (arm, _cfg) in configs.items():
        base = ref.get(rid)
        out[rid] = {}
        for k in varied:
            mine = flat[rid].get(k)
            text = setting_text(mine)
            if base is not None and base != rid and mine != flat[base].get(k):
                text = change_text(mine, flat[base].get(k))
            out[rid][k] = str(_value(text, arm))
    return out


def designs(root: Path, runs: list[dict], page_dir: Path) -> dict[str, dict]:
    """Campaign name -> description, baseline run ids, varied knobs and per-arm text."""
    by_campaign: dict[str, list[dict]] = {}
    for r in runs:
        if r.get("dir"):
            by_campaign.setdefault(r["campaign"], []).append(r)
    states = {}
    for name, cdir, _runs, _primary in campaigns(root):
        states.setdefault(name, read_json(cdir / "campaign_state.json"))
    out = {}
    for name, members in by_campaign.items():
        state = states.get(name, {})
        configs, text = {}, {}
        for r in members:
            cfg = read_json((page_dir / r["dir"]).resolve() / "resolved_config.json")
            if cfg:
                configs[r["id"]] = (r["name"], cfg)
                meta = cfg.get("metadata") or {}
                text[r["id"]] = {k: meta[k] for k in _ARM_TEXT if meta.get(k)}
        varied, values, drift = arm_diff(configs)
        varied = by_interest(varied, values)
        roles = _roles(state, members)
        baselines = [rid for rid, role in roles.items() if role == "baseline"]
        ref = reference(
            values, baselines, {r["id"]: (r.get("R"), r.get("pattern")) for r in members}
        )
        out[name] = {
            "description": state.get("description"),
            "baselines": baselines,
            "ref": ref,
            "roles": roles,
            "varied": varied,
            "values": values,
            "shown": shown_settings(configs, varied, ref),
            "setting_labels": {k: setting_label(k) for k in varied},
            "short": dict(
                zip([r["id"] for r in members], short_labels([r["name"] for r in members]), strict=True)
            ),
            "drift": drift,
            "text": text,
        }
    return out
