"""``spectramr audit`` on a checkpoint-operation YAML (``operation: <name>``)."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from spectramr.config.io import load_yaml_strict


def top_level_keys(config_path: str) -> frozenset[str]:
    """The keys of the YAML's top level; none where it does not parse, which its own load reports."""
    try:
        raw = load_yaml_strict(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return frozenset()
    return frozenset(raw) if isinstance(raw, dict) else frozenset()


def _phys_residual_probe(block: Any, settings: Any, device: str) -> Any:
    from spectramr.infrastructure.validation.phys_residual_conformal_probe import (
        phys_residual_conformal_probe,
    )

    return phys_residual_conformal_probe(block, settings, device=device)


# Operations with a Tier-2 mechanism probe; the others are audited at Tier 0 only.
_OPERATION_PROBES: dict[str, Callable[[Any, Any, str], Any]] = {
    "phys_residual_conformal": _phys_residual_probe,
}


def _fail_record(config_path: str, category: str, message: str, fix_hint: str) -> dict[str, Any]:
    return {
        "tier": 0,
        "category": category,
        "passed": False,
        "severity": "error",
        "config_path": config_path,
        "message": message,
        "fix_hint": fix_hint,
    }


def _emit(args: argparse.Namespace, config_path: str, records: list[dict[str, Any]]) -> None:
    passed = all(r["passed"] for r in records)
    if args.json:
        print(
            json.dumps(
                {"config_path": config_path, "results": records, "passed": passed},
                indent=2,
                default=str,
            )
        )
        return
    from spectramr.cli._rendering import console

    for r in records:
        mark = "[green]✅[/]" if r["passed"] else "[bold red]❌[/]"
        console.print(f"{mark} [cyan]\\[{r['category']}][/] {r['message']}")
        if not r["passed"] and r.get("fix_hint"):
            console.print(f"     [dim]fix:[/] [italic]{r['fix_hint']}[/]")


def _audit_operation(args: argparse.Namespace, config_path: str) -> int:
    """Tier-0 validation of an operation YAML, plus its Tier-2 probe under ``--probe``. Exit 0 pass / 2 fail."""
    from spectramr.config.schemas.checkpoint_op import CheckpointOpConfig
    from spectramr.infrastructure.checkpoint_ops import data_overrides
    from spectramr.infrastructure.checkpoint_ops import runner_io as io
    from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op

    try:
        raw = load_yaml_strict(Path(config_path).read_text(encoding="utf-8")) or {}
        cfg = CheckpointOpConfig.model_validate(raw)
        entry = get_checkpoint_op(cfg.operation)
        block = entry.config.model_validate(cfg.block)
        overrides = data_overrides.source_overrides(
            cfg.data,
            read_by_loaders={io.LOADERS[n].manifest_key for n in entry.loaders if n in io.LOADERS},
        )
        limit = getattr(entry.cls, "max_sources", None)
        if limit is not None and len(cfg.sources) > limit:
            raise ValueError(
                f"operation {entry.name!r} takes at most {limit} source(s); got {len(cfg.sources)}"
            )
    except Exception as exc:
        _emit(
            args,
            config_path,
            [_fail_record(config_path, "schema", str(exc), "Fix the operation YAML.")],
        )
        return 2

    records = [
        {"tier": 0, "category": "schema", "passed": True, "severity": "info", "config_path": config_path,
         "message": f"operation {cfg.operation!r} declaration resolves."}
    ]  # fmt: skip
    probe_fn = _OPERATION_PROBES.get(cfg.operation)
    if args.probe and probe_fn is not None:
        records.append(_probe_record(args, config_path, entry, cfg, block, overrides, probe_fn))
    _emit(args, config_path, records)
    return 0 if all(r["passed"] for r in records) else 2


def _probe_record(args: argparse.Namespace, config_path: str, entry: Any, cfg: Any, block: Any,
                  overrides: dict[str, str], probe_fn: Callable[[Any, Any, str], Any]) -> dict[str, Any]:  # fmt: skip
    from spectramr.cli.commands.audit_probe_gate import _gate_probe_acceleration
    from spectramr.infrastructure.checkpoint_ops import runner_io as io
    from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport

    try:
        settings = io.load_settings(entry, cfg.sources[0], overrides)
    except Exception as exc:
        return _fail_record(
            config_path, "tier2_probe", f"cannot build the source run's settings for the probe: {exc}",
            "Point sources[0] at a schema-2 checkpoint with resolved_config.json beside it.",
        )  # fmt: skip
    gate = HealthCheckReport()
    decision = _gate_probe_acceleration(args, settings, gate)
    if decision is None:
        return _fail_record(config_path, "tier2_probe", "; ".join(r.message for r in gate.errors),
                            "Run on an accelerator or pass --device cpu.")  # fmt: skip
    probe = probe_fn(block, settings, decision.device)
    record = probe.to_dict()
    record.update(
        tier=2,
        config_path=config_path,
        accelerated=decision.accelerated,
        device_source=decision.source,
    )
    return record
