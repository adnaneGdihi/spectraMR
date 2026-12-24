"""Command construction and derived reports of ``spectramr profile``, split from :mod:`spectramr.cli.profile_cli`."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from spectramr.cli.profile_backends import BackendChoice, build_torch_command
from spectramr.cli.profile_command import build_child_argv, build_scalene_command
from spectramr.cli.profile_paths import ProfilePaths

logger = logging.getLogger(__name__)


def _build_argv(args: argparse.Namespace, choice: BackendChoice, paths: ProfilePaths) -> list[str]:
    """The command the resolved backend runs; the verb argv inside it is the same for both."""
    if choice.applied == "torch":
        child = build_child_argv(args, child_run_dir=paths.child_run_dir)
        return build_torch_command(child, out_dir=paths.profile_dir, iterations=args.iterations)
    return build_scalene_command(args, child_run_dir=paths.child_run_dir, outfile=paths.outfile)


def _split_phases(paths: ProfilePaths) -> dict[str, Any]:
    """Post-process the written profile into per-phase reports.

    Fail-open by design: the expensive artifact — the full profile — already
    exists and is valid, so a splitter problem degrades one derived view rather
    than failing a run that may have taken hours. The reason is recorded in the
    manifest instead of being inferred from a missing directory.
    """
    from spectramr.cli.profile_phase_reports import write_phase_reports

    try:
        profile_json = json.loads(paths.outfile.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Phase split skipped — could not read the profile: %s", exc)
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    return write_phase_reports(paths.profile_dir, profile_json)


def _write_hotspots(paths: ProfilePaths) -> dict[str, Any]:
    """Derive ``hotspots.json`` from the written profile; fail-open like the split."""
    from spectramr.cli.profile_hotspots import write_hotspots

    try:
        return write_hotspots(paths.outfile, paths.profile_dir / "hotspots.json")
    except (OSError, ValueError) as exc:
        logger.warning("Hotspot report skipped: %s", exc)
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
