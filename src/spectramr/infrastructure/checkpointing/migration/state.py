"""One pre-1.0 file as a schema-1 RunState: meta, topology, EMA counter and duplicates."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.layout import native_tag
from spectramr.infrastructure.checkpointing.migration.commit import assert_same
from spectramr.infrastructure.checkpointing.migration.envelopes import (
    SIDECAR,
    load_legacy,
    manifest_entry,
    to_parts,
)
from spectramr.infrastructure.checkpointing.migration.plan import Plan, name_step
from spectramr.infrastructure.checkpointing.migration.to_v2 import read_facts, synthesize_manifest
from spectramr.infrastructure.checkpointing.payload import CONVERTER, build_meta

_PIPELINE_MODELS = frozenset({"generator", "discriminator"})


def recorded_topology(topology: Any) -> dict[str, Any] | None:
    # The director wrote parallel_strategy=None for the plain single-process path.
    if not isinstance(topology, Mapping) or "world_size" not in topology:
        return None
    return {
        "world_size": int(topology["world_size"]),
        "parallel_strategy": topology.get("parallel_strategy") or "none",
    }


def fill_topology(cli: dict[str, Any], siblings: list[dict], deepspeed: bool) -> dict[str, Any]:
    """For a file without a record: the flags, else the run's one recorded value, else defaults."""
    sibling = siblings[0] if len({tuple(s.items()) for s in siblings}) == 1 else {}
    default = {"world_size": 1, "parallel_strategy": "deepspeed" if deepspeed else "none"}
    return {
        k: cli.get(k) if cli.get(k) is not None else sibling.get(k, default[k]) for k in default
    }


def _ema_counter(payloads: list[tuple[Path, str, dict]], step: int) -> tuple[int, str] | None:
    """The EMA counter a same-step periodic file recorded, for a sidecar saved without one."""
    for path, kind, payload in payloads:
        shadow = payload.get("ema_state" if kind == "director" else "ema_state_dict") or {}
        position = payload.get("global_step" if kind == "director" else "step")
        if kind != "consolidated" and position == step and "_ema_num_updates" in shadow:
            return int(shadow["_ema_num_updates"]), path.name
    return None


def check_sidecar(run_dir: Path, best: dict[str, Any] | None, folded: bool) -> None:
    """Refuse to delete a sidecar whose EMA is in no converted file."""
    sidecar = run_dir / "checkpoints" / SIDECAR
    if not sidecar.is_file() or folded:
        return
    weights = load_legacy(sidecar)["generator"]
    if best is None or "ema" not in best:
        raise ValueError(f"{SIDECAR} holds an EMA that no converted best file carries")
    assert_same(dict(weights), best["ema"]["generator"], SIDECAR)


def convert_one(path: Path, role: str, kind: str, payload: dict, ctx: dict) -> dict[str, Any]:
    plan: Plan = ctx["plan"]
    if kind == "consolidated" and role != "best":
        # Only the DeepSpeed best was a bare state dict; under another name the best's
        # position and EMA would be stamped on weights of an unknown step.
        raise ValueError(f"{path.name} is a bare state dict, whose step is unrecorded")
    extras = ctx["extras"] if kind == "consolidated" else None
    counter = _ema_counter(ctx["payloads"], int(extras["step"])) if extras else None
    parts, info = to_parts(
        payload,
        kind,
        seed_early_stopping=ctx["seed"],
        consolidated=extras,
        engine_keys=plan.engine_keys,
        ema_count=counter and counter[0],
    )
    unexpected = sorted(set(parts["models"]) - _PIPELINE_MODELS)
    if unexpected or "generator" not in parts["models"]:
        raise ValueError(
            f"{path.name}: models {sorted(parts['models'])} are not "
            f"{sorted(_PIPELINE_MODELS)}; a resume would refuse the file"
        )
    if (named := name_step(path)) is not None and named != info["step"]:
        raise ValueError(f"{path.name} names step {named} but holds step {info['step']}")
    recorded = recorded_topology(info["topology"])
    best = None
    if role == "best":
        entry = manifest_entry(ctx["run_dir"], path.name)
        best = info["best_metric"] or (
            {"name": entry["metric_name"], "value": float(entry["metric_value"])}
            if entry.get("metric_name") and entry.get("metric_value") is not None
            else {"name": "unrecorded", "value": float("nan")}
        )
    tag = "best" if role == "best" else native_tag(info["step"])
    # A pre-1.0 file recorded none of the manifest's facts: they come from the run's provenance.json.
    manifest, _recovered, _defaulted = synthesize_manifest(
        {}, read_facts(ctx["run_dir"]), source=path.name, from_schema=0
    )
    meta = build_meta(
        role=role,
        reason="best" if role == "best" else "periodic",
        epoch=info["epoch"],
        step=info["step"],
        fmt=ctx["fmt"],
        topology=recorded or ctx["topology"],
        best_metric=best,
        native_tag=tag if plan.has_tag(tag) else None,
        manifest=manifest,
    )
    ema_source = (
        "recorded"
        if not info["ema_count_assumed"]
        else f"from {counter[1]}"
        if counter
        else "assumed equal to the step"
    )
    dropped = list(info["dropped"])
    if role == "step":
        # A step file's metric has no place outside a best file's meta. Keyed on what
        # is present: the safetensors writer kept the value but dropped the name.
        names = ("best_metric_name", "best_metric_value", "metric_name", "metric_value")
        dropped += [k for k in names if payload.get(k) is not None]
    if payload.get("early_stopping_state"):
        early_stopping = "recorded"
    elif "early_stopping" in parts:
        # A pre-#2304 resume read the best file's record whatever its step.
        early_stopping = f"seeded from {ctx['seed_from']}"
    else:
        early_stopping = None
    notes = []
    if "discriminator" in parts.get("optim", {}) and "discriminator" not in parts["models"]:
        # The pre-1.0 service saved this optimizer but never the discriminator itself.
        notes.append("discriminator optimizer kept without discriminator weights")
    meta["conversion"] = {
        "tool": CONVERTER,
        "from": path.name,
        "envelope": kind,
        "dropped": dropped,
        "topology_assumed": recorded is None,
        "ema_num_updates": ema_source if "ema" in parts else None,
        "early_stopping": early_stopping,
        "notes": notes,
    }
    return {"meta": meta, **parts}


def dedupe(converted: list[tuple[Path, dict, Path]]) -> tuple[list, list[Path]]:
    """One state per target; a second source of the same target must hold the same state."""
    by_target: dict[Path, tuple[Path, dict, Path]] = {}
    duplicates: list[Path] = []
    # checkpoint_last.* sorts after the periodic name it duplicates, so it is the one retired.
    for src, state, target in sorted(converted, key=lambda c: "last" in c[0].name):
        if target not in by_target:
            by_target[target] = (src, state, target)
            continue
        kept = by_target[target][1]
        # meta differs by construction (its conversion.from); every other part must match.
        assert_same(
            {k: v for k, v in kept.items() if k != "meta"},
            {k: v for k, v in state.items() if k != "meta"},
            f"{src.name} vs {target.name}",
        )
        kept["meta"]["conversion"].setdefault("duplicates", []).append(src.name)
        duplicates.append(src)
    return list(by_target.values()), duplicates
