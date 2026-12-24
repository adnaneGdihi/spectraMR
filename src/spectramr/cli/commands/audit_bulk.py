"""``spectramr audit`` over a directory of configs."""

import argparse
from pathlib import Path
from typing import Any

from spectramr.cli.commands import audit_one


def _bulk_counts(report: Any) -> tuple[int, int]:
    """(errors, warnings) of a health report, as the report itself defines them."""
    return len(getattr(report, "errors", []) or []), len(getattr(report, "warnings", []) or [])


def _excluded_by_patterns(rel_path: str, name: str, patterns: list[str]) -> bool:
    """Return True if ``rel_path`` or ``name`` matches any exclude pattern.

    Patterns use fnmatch glob syntax. A bare substring (no ``*``/``?``/``[``)
    is wrapped as ``*pattern*`` so ``--exclude ablation`` behaves intuitively.
    ``rel_path`` should use ``/`` separators (``Path.as_posix()``); matching it
    (not just the basename) is what lets ``*ablation*`` catch arms inside an
    ``ablations/`` subdirectory whose own filename has no "ablation" token.
    """
    import fnmatch

    for raw in patterns:
        pat = raw if any(c in raw for c in "*?[") else f"*{raw}*"
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


def _collect_audit_yamls(root: Path, excludes: list[str]) -> tuple[list[Path], int]:
    """YAMLs under ``root`` to audit, and how many ``excludes`` dropped.

    Skip rules read the path relative to ``root``, so auditing a root that itself sits
    under a dot directory (``.claude/worktrees/...``) still collects its files.
    """
    # Archives, partial dataset/template snippets and manifests are building blocks
    # consumed by other YAMLs, not configs that go through the full TrainingSettings schema.
    skip_parts = {"archive", "inprogress_backup", "templates", "datasets", "roadmap"}
    skip_prefixes = (".backup_", ".")
    n_excluded = 0
    yamls: list[Path] = []
    for p in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        rel_parts = p.relative_to(root).parts
        if any(part in skip_parts for part in rel_parts):
            continue
        if any(part.startswith(skip_prefixes) for part in rel_parts):
            continue
        if excludes and _excluded_by_patterns(p.relative_to(root).as_posix(), p.name, excludes):
            n_excluded += 1
            continue
        yamls.append(p)
    return yamls, n_excluded


def _audit_bulk(args: argparse.Namespace) -> int:
    """Recursively audit every YAML under a directory.

    Compact per-file output line + aggregate summary at end. Skips
    backup / archive directories so the report stays focused on live
    experiments. ``--exclude PATTERN`` (repeatable) drops further YAMLs by
    path/filename glob — e.g. ``--exclude '*ablation*'`` to focus on training
    arms.
    """
    import json
    from collections import Counter
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.inference import (
        collect_all_recommendations,
        derive_tags,
    )

    root: Path = args.config
    excludes: list[str] = list(getattr(args, "exclude", None) or [])
    yamls, n_excluded = _collect_audit_yamls(root, excludes)

    if not yamls:
        # An empty collection is a failed audit (exit 2 = errors), never a pass.
        print(f"No YAML files under {root}")
        return 2

    n_pass = n_warn = n_err = n_schema_err = 0
    rec_code_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    per_file: list[dict] = []
    rec_examples: dict[str, str] = {}  # code -> first file that triggered it

    # Rich-console rendering: ANSI when TTY, plain when piped. The JSON path uses ``json.dumps``
    # directly and is unaffected.
    from spectramr.cli._rendering import console

    console.print(f"[bold]# Bulk audit:[/] {len(yamls)} YAML(s) under {root}")
    if excludes:
        console.print(f"[dim]  --exclude {excludes} → skipped {n_excluded} YAML(s)[/]")
    console.print()

    for path in yamls:
        rel = str(path.relative_to(root))
        try:
            cfg = TrainingSettings.from_yaml(str(path))
        except Exception as exc:
            n_schema_err += 1
            n_err += 1
            console.print(f"[bold red]❌[/] {rel:<70}  [red]schema error:[/] {str(exc)[:80]}")
            per_file.append({"path": rel, "outcome": "schema_error", "error": str(exc)})
            continue

        try:
            report = audit_one._audit_report(str(path), cfg)
        except Exception as exc:
            n_schema_err += 1
            n_err += 1
            console.print(
                f"[bold red]❌[/] {rel:<70}  [red]audit report crashed:[/] {str(exc)[:80]}"
            )
            continue

        try:
            tags = derive_tags(cfg)
        except Exception:
            tags = []
        try:
            recs = collect_all_recommendations(cfg)
        except Exception:
            recs = []

        for t in tags:
            # Tag distribution counts: only summarize the fact that tag
            # is set, not all values (values are too varied to chart).
            if isinstance(t.value, bool) and t.value:
                tag_counts[t.name] += 1
            else:
                tag_counts[f"{t.name}={t.value}"] += 1
        for r in recs:
            rec_code_counts[r.code] += 1
            rec_examples.setdefault(r.code, rel)

        # The report owns the definition (a *failed* result of that severity): counting severities
        # here would fail a bulk run under --strict on a passed-with-warning advisory while the
        # single-arm audit exits 0.
        n_e, n_w = _bulk_counts(report)
        outcome: str
        icon_markup: str
        outcome_style: str
        if n_e:
            n_err += 1
            outcome = "ERROR"
            icon_markup = "[bold red]❌[/]"
            outcome_style = "red"
        elif n_w:
            n_warn += 1
            outcome = "WARN" if not args.strict else "ERROR(strict)"
            if args.strict:
                icon_markup = "[bold red]❌[/]"
                outcome_style = "red"
                n_err += 1
            else:
                icon_markup = "[yellow]⚠[/] "
                outcome_style = "yellow"
        else:
            n_pass += 1
            outcome = "ok"
            icon_markup = "[green]✅[/]"
            outcome_style = "green"

        rec_marker = f"  [dim]+{len(recs)}rec[/]" if recs else ""
        console.print(f"{icon_markup} {rel:<70}  [{outcome_style}]{outcome:<13}[/]{rec_marker}")
        per_file.append(
            {
                "path": rel,
                "outcome": outcome,
                "n_errors": n_e,
                "n_warnings": n_w,
                "n_recommendations": len(recs),
                "tags": [{"name": t.name, "value": t.value} for t in tags],
                "recommendation_codes": [r.code for r in recs],
                "error_check_names": [
                    getattr(x, "check_name", "?")
                    for x in report.results
                    if getattr(x, "severity", "") == "error"
                ],
                "warning_check_names": [
                    getattr(x, "check_name", "?")
                    for x in report.results
                    if getattr(x, "severity", "") == "warning"
                ],
            }
        )

    # ── Aggregate summary ────────────────────────────────────────────
    console.print()
    console.print("[dim]" + ("─" * 80) + "[/]")
    console.print(
        f"[bold]SUMMARY[/]  total={len(yamls)}  "
        f"[green]✅ pass={n_pass}[/]  "
        f"[yellow]⚠ warn={n_warn}[/]  "
        f"[bold red]❌ err={n_err}[/]"
    )
    if n_schema_err:
        console.print(f"         [dim](of which schema errors: {n_schema_err})[/]")

    if tag_counts:
        console.print()
        console.print("[bold]\\[TAG DISTRIBUTION][/]  [dim](across all audited YAMLs)[/]")
        for name, count in tag_counts.most_common(20):
            console.print(f"  [cyan]{count:>4}[/]  {name}")

    if rec_code_counts:
        from spectramr.infrastructure.validation.recommendations import DIAGNOSTIC_CODES

        console.print()
        console.print(
            "[bold]\\[TOP RECOMMENDATIONS][/]  [dim](compiler-style design suggestions)[/]"
        )
        for code, count in rec_code_counts.most_common(15):
            title = DIAGNOSTIC_CODES.get(code, "(unknown code)")
            example = rec_examples.get(code, "")
            console.print(f"  [cyan]{count:>4}[/]  [yellow]{code}[/]  {title}")
            if example:
                console.print(f"        [dim]first seen in: {example}[/]")

    if args.json:
        payload = {
            "root": str(root),
            "total": len(yamls),
            "pass": n_pass,
            "warn": n_warn,
            "err": n_err,
            "schema_err": n_schema_err,
            "tag_counts": dict(tag_counts),
            "recommendation_counts": dict(rec_code_counts),
            "files": per_file,
        }
        # Print JSON below the human-readable summary so both modes
        # work for piping (`audit --dir X --json | jq ...`).
        print()
        print("[JSON]")
        print(json.dumps(payload, indent=2, default=str))

    if n_err:
        return 2
    if n_warn:
        return 2 if args.strict else 1
    return 0
