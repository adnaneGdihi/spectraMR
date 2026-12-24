"""``spectramr audit``."""

import argparse
from pathlib import Path

from spectramr.cli.commands.audit_bulk import _audit_bulk
from spectramr.cli.commands.audit_one import _audit_one


def audit(args: argparse.Namespace) -> int:
    """Tier 0+1 (+ optional Tier 2) audit of one experiment YAML or a folder.

    Single-file mode (positional is a file): full report — Spec Card,
    Tags, all checks, Recommendations.

    Bulk mode (positional is a directory): recursively globs ``*.yaml`` /
    ``*.yml`` (skipping ``archive/`` / ``.backup_*`` / ``inprogress_backup/``),
    runs the same audit on each, prints one compact line per file plus
    an aggregate summary at the end (totals, top-recurring AUDIT-Rxxx
    recommendation codes, tag distribution).

    Exit codes (single-file): 0 pass / 1 warnings / 2 errors. Bulk mode
    returns 2 if any file fails, 1 if any has warnings, 0 if all clean.

    Under ``--strict`` (the smoke-wrapper default), warnings → errors.
    """
    if args.config.is_dir():
        return _audit_bulk(args)
    return _audit_one(args, str(args.config))


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # ── Audit command (Tier 0+1, optionally Tier 2) ──
    audit_parser = subparsers.add_parser(
        "audit",
        help=(
            "Audit an experiment YAML against the v1.0 schema (Tier 0), "
            "ConfigHealthChecker (Tier 1), and optionally a synthetic "
            "forward probe (Tier 2 with --probe). Exit code: 0 pass, "
            "1 warnings only, 2 errors."
        ),
    )
    audit_parser.add_argument("config", type=Path, help="Path to experiment YAML")
    audit_parser.add_argument(
        "--probe",
        action="store_true",
        help="Run the Tier-2 synthetic forward probe (~30 s, instantiates the model).",
    )
    audit_parser.add_argument(
        "--device",
        default=None,
        metavar="DEVICE",
        help=(
            "Device for the Tier-2 probe: auto | cuda | cuda:<idx> | cpu. "
            "Default: follow the config's own device, so the probe exercises "
            "the device the real run will use. The probe MUST run on an "
            "accelerator — a CPU probe cannot catch CUDA OOM or AMP/GradScaler "
            "traps, which are its whole point — so --probe FAILS when no "
            "accelerator is available. Pass --device cpu (or FORCE_CPU=true) to "
            "deliberately accept a degraded, non-accelerated probe."
        ),
    )
    audit_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a structured JSON report instead of human-readable text.",
    )
    audit_parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Promote every warning to an error (exit 2 instead of 1). "
            "ON by default: CLAUDE.md non-negotiable 4 says a "
            "passed-with-warnings audit is not a pass, because that is the "
            "state that masks identity collapse, dropped losses and "
            "val-time OOM. Pass --no-strict to accept warnings with exit 1; "
            "per-arm opt-out belongs in the config "
            "(synthetic_forward_probe_skip), not on the command line."
        ),
    )
    audit_parser.add_argument(
        "--override",
        "-O",
        action="append",
        metavar="KEY=VALUE",
        help="Override config values as train does, e.g. a campaign's config_overrides.",
    )
    audit_parser.add_argument(
        "--noise",
        action="store_true",
        help=(
            "Use white noise instead of a Shepp-Logan phantom for the "
            "Tier-2 probe input. Default is the phantom — its visible "
            "structure makes saved probe images inspectable."
        ),
    )
    audit_parser.add_argument(
        "--write-resolved-config",
        type=Path,
        metavar="DIR",
        default=None,
        help=(
            "Write resolved_config.json (config + _ledger) into DIR. The audit "
            "resolves the same config training will, so this records every "
            "dropped / defaulted / rewritten knob BEFORE any GPU time is spent."
        ),
    )
    audit_parser.add_argument(
        "--save-probe-images",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "If set, write the probe's input / output / target as PNG "
            "mosaics into DIR. One file per role per arm. Useful for "
            "eyeballing whether channels / k-space ↔ image conversions "
            "are handled correctly."
        ),
    )
    audit_parser.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="PATTERN",
        help=(
            "Bulk mode only: skip YAMLs whose path (relative to the audited "
            "directory) or filename matches PATTERN. Glob syntax (fnmatch); a "
            "bare substring is wrapped as '*PATTERN*'. Repeatable. Canonical "
            "use: --exclude '*ablation*' to focus the audit on training arms "
            "(matches both ablations/ subdirs and *ablation* filenames)."
        ),
    )
    audit_parser.set_defaults(func=audit)
