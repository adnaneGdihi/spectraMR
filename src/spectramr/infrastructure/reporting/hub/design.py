"""What a campaign set out to test: its description, its arms and the knobs they vary.

The arm diff compares each run's ``resolved_config.json`` with the others in its campaign.
Each run's own folder name is replaced by a placeholder first, so per-arm output paths do
not read as a design choice. Keys absent from some runs are schema drift between code
versions, not a factor, and are counted rather than shown.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .discover import campaigns, read_json

# Mirrors, free text and bookkeeping that differ between arms without being a factor.
_NOT_A_FACTOR = re.compile(
    r"^(_|metadata\.|logging\.|provenance\.)|(output_dir|method_name|run_name|experiment_name)$"
)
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
        if not all(k in f for f in flat.values()):
            drift += 1
            continue
        if len({json.dumps(f[k], sort_keys=True, default=str) for f in flat.values()}) > 1:
            varied.append(k)
    return varied, {rid: {k: f[k] for k in varied} for rid, f in flat.items()}, drift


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

    return {rid: min(bases, key=lambda b: key(rid, b)) for rid in values}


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
        roles = _roles(state, members)
        baselines = [rid for rid, role in roles.items() if role == "baseline"]
        out[name] = {
            "description": state.get("description"),
            "baselines": baselines,
            "ref": reference(
                values, baselines, {r["id"]: (r.get("R"), r.get("pattern")) for r in members}
            ),
            "roles": roles,
            "varied": varied,
            "values": values,
            "drift": drift,
            "text": text,
        }
    return out
