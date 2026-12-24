"""Console side of :mod:`spectramr.core.dispatch_snapshot`: the task-start report and the submit CLI.

``python -m spectramr.tools.dispatch_snapshot_cli --manifest M --repo-root R`` records the
snapshot before an array is submitted. Stdlib only, like the core module, because the submit
wrapper runs it with whatever ``python3`` it finds.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from typing import Any

from spectramr.core.dispatch_snapshot import DispatchSnapshotError, write_snapshot
from spectramr.core.env_names import SPECTRAMR_DISPATCH_ALLOW_DRIFT

__all__ = ["main", "report_snapshot"]


def report_snapshot(verdict: Mapping[str, Any]) -> None:
    """One line for a verified task; a loud stderr block for anything else."""
    link = f" (requeued link {verdict['restart_count']})" if verdict["restart_count"] else ""
    if verdict["status"] == "verified":
        print(f"[SNAPSHOT] verified{link}: HEAD {verdict['current_head']}, config sha256 unchanged")
        return
    if verdict["status"] == "absent":
        print(
            f"[SNAPSHOT] WARNING{link}: no submit-time snapshot at {verdict['snapshot']} "
            "(manifest predates #2662); HEAD and config drift are NOT checked for this task.",
            file=sys.stderr,
        )
        return
    lines = "\n".join(f"[SNAPSHOT]   - {d}" for d in verdict["drift"])
    print(
        f"[SNAPSHOT] DRIFT ALLOWED by {SPECTRAMR_DISPATCH_ALLOW_DRIFT}=1{link}; this task "
        f"does NOT run what the array was submitted with:\n{lines}",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dispatch_snapshot",
        description="Record HEAD and per-config sha256 beside an array manifest.",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args(argv)
    try:
        out = write_snapshot(args.manifest, args.repo_root)
    except DispatchSnapshotError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1
    record = json.loads(out.read_text())
    dirty = " (tracked files modified: uncommitted code is NOT covered)" if record["dirty"] else ""
    print(
        f"Code snapshot: HEAD {record['head']}{dirty}, {len(record['configs'])} config(s) -> {out}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - module CLI entry
    raise SystemExit(main())
