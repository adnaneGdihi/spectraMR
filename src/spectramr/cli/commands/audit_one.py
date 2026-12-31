"""``spectramr audit`` on one config."""

import argparse
from pathlib import Path
from typing import Any

from spectramr.cli.commands._shared import _apply_log_level
from spectramr.cli.commands.audit_probe_gate import _gate_probe_acceleration


def _audit_ledger_block(config: object, *, health_report: object = None) -> dict:
    """The ``_ledger`` block for the audit's own report.

    Produced by the same SSOT train uses, so the pre-flight and the run cannot
    describe the same config differently.
    """
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        build_resolved_config_payload,
    )

    payload = build_resolved_config_payload(
        config, health_report=health_report, ledger_source="audit"
    )
    return payload["_ledger"]


def _audit_report(config_path: str, config: Any) -> Any:
    """The Tier-0/1 report both audit surfaces share (``strict_audit``'s, plus the plane pre-flight)."""
    from spectramr.cli.commands.audit_plane import plane_preflight_result
    from spectramr.infrastructure.validation.strict_audit import audit_report

    report = audit_report(config_path, config)
    report.results.append(plane_preflight_result(config))
    return report


def _audit_one(args: argparse.Namespace, config_path: str) -> int:
    """Single-file audit — extracted from the old ``audit`` body."""
    import json

    from spectramr.cli.commands.audit_analysis import _audit_analysis
    from spectramr.cli.commands.audit_operation import _audit_operation, top_level_keys
    from spectramr.config.settings import TrainingSettings

    keys = top_level_keys(config_path)
    for root, audit in (("operation", _audit_operation), ("analysis", _audit_analysis)):
        if root in keys:  # a root of its own, not a training arm
            return audit(args, config_path)

    # Arm the substitution ledger BEFORE the config is resolved. The audit
    # resolves through the same ``_finalize_from_dict`` path as training, so it
    # already computed every drop — it just had nowhere to put them, because the
    # audit's report goes to stdout and under ``--json`` to a pipe. The one
    # surface whose job is to catch problems before GPU time was the one leaving
    # no artifact.
    from spectramr.core.execution_ledger import ExecutionLedger

    ExecutionLedger.begin_run(source=config_path)

    try:
        config = TrainingSettings.from_yaml(config_path)
        if getattr(args, "override", None):
            from spectramr.config.overrides import apply_overrides

            # The campaign's -O values, so the audit grades the config the run trains.
            config = apply_overrides(config, args.override)
        _apply_log_level(config)
    except Exception as exc:
        record = {
            "tier": 0,
            "category": "schema",
            "passed": False,
            "severity": "error",
            "config_path": config_path,
            "message": str(exc),
            "fix_hint": "Fix the YAML so it validates against TrainingSettings (Pydantic v2).",
        }
        if args.json:
            print(json.dumps({"results": [record], "passed": False}, indent=2, default=str))
        else:
            from spectramr.cli._rendering import console

            console.print(f"[bold red]❌[/] [cyan]\\[schema][/] {exc}")
        return 2

    # One gate, both surfaces: the audit runs the same ``ValidatorRegistry`` as ``train``, so it
    # cannot pass a config that ``train`` rejects at startup. Verdicts are bridged back to
    # HealthCheckResult so rendering, the --json payload and exit codes are shared.
    report = _audit_report(config_path, config)

    # Spec Card: human-readable summary of what the experiment actually
    # operates on at each layer (data shape/domain, model capabilities,
    # losses, adapters). Phase 1 prints it; Phase 2 uses the same
    # derivation for hard cross-checks. Never blocks. See
    # docs/superpowers/specs/2026-05-05-experiment-spec-card-and-adapters-design.md
    from spectramr.infrastructure.validation.spec_card import synthesize_spec_card

    try:
        spec_card_text = synthesize_spec_card(config)
    except Exception as _exc:  # never let card synthesis break audit
        spec_card_text = f"[SPEC] (card synthesis failed: {_exc})"

    # Phase 7: Tags + Recommendations. Tags describe the experiment;
    # recommendations are compiler-style design suggestions (AUDIT-Rxxx).
    # Both are info-level — they expand the report, never block.
    from spectramr.infrastructure.validation.inference import (
        collect_all_recommendations,
        derive_tags,
    )

    try:
        tags = derive_tags(config)
    except Exception as _exc:
        tags = []
    try:
        recommendations = collect_all_recommendations(config)
    except Exception as _exc:
        recommendations = []

    probe_record = None
    probe_decision = _gate_probe_acceleration(args, config, report)
    probe_device = probe_decision.device if probe_decision is not None else None

    if args.probe and probe_decision is not None:
        # The operator_id paradigm's conditioner returns a parameter dict, not
        # an image, so the generic image-shape probe does not apply — dispatch
        # to the paradigm-specific Tier-2 probe (adjoint identity, exp(Ω(0))=I,
        # finite operator action, non-zero NLL gradient). See
        # spectramr.infrastructure.validation.operator_id_probe.
        if getattr(getattr(config, "training", None), "equivariant_imaging", None) is not None:
            # Equivariant Imaging owns its objective (measurement consistency +
            # equivariance via context["transformed_recon"]); the generic loss
            # probe cannot supply that context. Dispatch to the paradigm-specific
            # mechanism-fires probe (numeric sensing_margin + non-zero equivariance
            # gradient on the configured model). See equivariant_imaging_probe.
            from spectramr.infrastructure.validation.equivariant_imaging_probe import (
                ei_forward_probe,
            )

            probe = ei_forward_probe(config, device=probe_device)
        elif getattr(getattr(config, "training", None), "operator_id", None) is not None:
            from spectramr.infrastructure.validation.operator_id_probe import (
                operator_id_forward_probe,
            )

            probe = operator_id_forward_probe(config, device=probe_device)
        else:
            from spectramr.infrastructure.validation.forward_probe import (
                synthetic_forward_probe,
            )

            probe = synthetic_forward_probe(
                config,
                device=probe_device,
                backward=True,
                use_phantom=not args.noise,
                save_images_dir=(str(args.save_probe_images) if args.save_probe_images else None),
                arm_name=Path(config_path).stem,
            )
        probe_record = probe.to_dict()
        probe_record["tier"] = 2
        probe_record["config_path"] = config_path
        # Stamp the resolved device decision so the smoke/triage tooling can
        # tell a real (accelerated) probe from a degraded CPU one.
        probe_record["accelerated"] = probe_decision.accelerated
        probe_record["device_source"] = probe_decision.source

    if args.json:
        payload = {
            "config_path": config_path,
            "spec_card": spec_card_text,
            "tags": [
                {
                    "name": t.name,
                    "value": t.value,
                    "derived_from": list(t.derived_from),
                    "note": t.note,
                }
                for t in tags
            ],
            "recommendations": [
                {
                    "code": r.code,
                    "title": r.title,
                    "detail": r.detail,
                    "level": r.level.value,
                    "yaml_keys": list(r.yaml_keys),
                    "suggested_yaml": r.suggested_yaml,
                    "references": list(r.references),
                }
                for r in recommendations
            ],
            "tier_0_1": report.to_dict(),
            "tier_2": probe_record,
            # What the declaration lost on the way to the resolved settings.
            # Same block train stamps into resolved_config.json, produced by the
            # same SSOT so the two surfaces cannot describe it differently.
            "_ledger": _audit_ledger_block(config, health_report=report),
            "passed": report.passed and (probe_record is None or probe_record["passed"]),
        }
        print(json.dumps(payload, indent=2, default=str))
    else:
        # Rich-console rendering: ANSI when TTY, plain when piped; the JSON path above is
        # unaffected.
        from spectramr.cli._rendering import console

        console.print(spec_card_text)
        if tags:
            console.print()
            console.print("[bold]\\[TAGS][/]")
            for t in tags:
                src_anchor = f" ← {','.join(t.derived_from)}" if t.derived_from else ""
                console.print(f"  [cyan]{t.name:<24}[/] = {t.value}[dim]{src_anchor}[/]")
                if t.note:
                    console.print(f"  {'':<24}   [dim]{t.note}[/]")
        console.print()
        for r in report.results:
            console.print(r)  # uses HealthCheckResult.__rich__
        if probe_record is not None:
            if probe_record["passed"]:
                console.print(f"[green]✅[/] [cyan]\\[tier2_probe][/] {probe_record['message']}")
            else:
                console.print(f"[bold red]❌[/] [cyan]\\[tier2_probe][/] {probe_record['message']}")
                if probe_record.get("fix_hint"):
                    console.print(f"     [dim]fix:[/] [italic]{probe_record['fix_hint']}[/]")
        if recommendations:
            console.print()
            console.print(f"[bold]\\[RECOMMENDATIONS][/] {len(recommendations)} suggestion(s)")
            for r in recommendations:
                marker = {"hint": "💡", "suggestion": "📌", "lint": "🧹"}.get(r.level.value, "•")
                console.print(f"  {marker} [yellow]{r.code}[/]  [bold]{r.title}[/]")
                # Indent multi-line detail
                for line in r.detail.split("\n"):
                    console.print(f"      {line}")
                if r.yaml_keys:
                    console.print(f"      [dim]keys:[/] {', '.join(r.yaml_keys)}")
                if r.suggested_yaml:
                    console.print("      [dim]suggested YAML:[/]")
                    for line in r.suggested_yaml.rstrip().split("\n"):
                        console.print(f"        [italic]{line}[/]")
                if r.references:
                    console.print(f"      [dim]see:[/] {', '.join(r.references)}")

    # Deposit the artifact if asked. Unlike the training pipeline this does NOT
    # soft-fail: the audit exists to report, so an audit that cannot write its
    # own record has failed at its job and must say so rather than exit 0.
    if getattr(args, "write_resolved_config", None):
        from spectramr.infrastructure.validation.resolved_config_writer import (
            write_resolved_config,
        )

        target = Path(args.write_resolved_config)
        target.mkdir(parents=True, exist_ok=True)
        written = write_resolved_config(target, config, health_report=report, ledger_source="audit")
        if not args.json:
            from spectramr.cli._rendering import console

            console.print(f"[dim]wrote {written}[/dim]")

    # The verdict rule has one owner, shared with `train` (audit.enforce_at_train).
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code

    return audit_exit_code(
        report,
        strict=args.strict,
        probe_failed=probe_record is not None and not probe_record["passed"],
    )
