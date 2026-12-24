"""The 1 -> 2 publish phase: an in-place roll-forward journal, so a crashed conversion finishes.

Each file gets one ``replace`` step. A step finds its target in one of three states, told apart
by sha256: still the schema-1 original (archive it, then atomically replace it), already the
staged file (done), or anything else (a file this conversion did not write; refused and left
alone, which is also how a schema-2 file is never overwritten). The journal lives in
``checkpoints/.convert_v2.journal.json`` and is removed last; while it exists no reader selects
a checkpoint (``select.refuse_pending_conversion``).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.migration.commit import sha256_of
from spectramr.infrastructure.checkpointing.migration.journal import JournalError
from spectramr.infrastructure.checkpointing.migration.plan import STAGING_DIR
from spectramr.infrastructure.checkpointing.select import CONVERSION_JOURNAL_V2

ARCHIVE_DIR = ".schema1"
_VERSION = 1


def build_steps(
    staged: list[tuple[Path, Path]],
    originals: dict[Path, str],
    digests: dict[Path, str],
    ck: Path,
    *,
    archive: bool,
) -> list[dict[str, Any]]:
    return [
        {
            "op": "replace",
            "staged": str(temp.relative_to(ck)),
            "target": str(target.relative_to(ck)),
            "original_sha256": originals[target],
            "sha256": digests[target],
            "archive": str(Path(ARCHIVE_DIR) / target.name) if archive else None,
        }
        for temp, target in staged
    ]


def write_journal(ck: Path, steps: list[dict[str, Any]]) -> Path:
    path, temp = ck / CONVERSION_JOURNAL_V2, ck / f"{CONVERSION_JOURNAL_V2}.tmp"
    with temp.open("w") as handle:
        json.dump({"version": _VERSION, "steps": steps}, handle, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return path


def _state(step: dict[str, Any], ck: Path) -> str:
    """``done``, ``pending`` or a refusal: what the step's target holds right now."""
    target = ck / step["target"]
    held = sha256_of(target) if target.is_file() and not target.is_symlink() else None
    if held == step["sha256"]:
        return "done"
    if held == step["original_sha256"] and (ck / step["staged"]).is_file():
        if sha256_of(ck / step["staged"]) != step["sha256"]:
            raise JournalError(f"{step['staged']} changed since it was verified")
        return "pending"
    raise JournalError(
        f"{step['target']} is neither the schema-1 file this conversion read nor the one it "
        "staged (a newer file?); it is left as is. Nothing was deleted: the journal and the "
        f"staged files in {ck / STAGING_DIR} are the record of this conversion."
    )


def _archive(step: dict[str, Any], ck: Path) -> None:
    if step["archive"] is None:
        return
    target, kept = ck / step["target"], ck / step["archive"]
    if kept.exists():
        if sha256_of(kept) != step["original_sha256"]:
            raise JournalError(f"{step['archive']} exists and is not the schema-1 original")
        return
    kept.parent.mkdir(exist_ok=True)
    try:
        os.link(target, kept)  # the old inode survives the replace; no copy
    except OSError:
        shutil.copy2(target, kept)


def run_journal(ck: Path) -> int:
    """Check every step, then apply them; returns the step count. Idempotent."""
    path = ck / CONVERSION_JOURNAL_V2
    journal = json.loads(path.read_text())
    if journal.get("version") != _VERSION:
        raise JournalError(f"{path} has version {journal.get('version')!r}, expected {_VERSION}")
    steps = journal["steps"]
    states = [_state(step, ck) for step in steps]
    for step, state in zip(steps, states, strict=True):
        if state == "pending":
            _archive(step, ck)
            os.replace(ck / step["staged"], ck / step["target"])
    shutil.rmtree(ck / STAGING_DIR, ignore_errors=True)
    path.unlink()
    return len(steps)
