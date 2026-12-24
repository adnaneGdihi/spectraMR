"""The publish phase as a roll-forward journal, so a crashed conversion finishes on a rerun.

Once every staged file has verified, the ordered publish steps are written to
``checkpoints/.convert_v1.journal.json``, then applied. Every step is idempotent: a step
whose effect is already on disk is skipped. A rerun that finds the journal checks every
step first, applies what remains, and removes the journal last. Steps are ordered:
- step files, then best, so a partial publish never makes best the newest resumable file (I2);
- per DeepSpeed root, the tag renames, then that root's ``latest``;
- the sweep: aliases, then sources and duplicates, then the sidecar and manifest.

A file in a target's place that this conversion did not put there (a schema-1 best a
resumed run wrote after a crash) is never overwritten or unlinked (C1).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.migration.commit import sha256_of
from spectramr.infrastructure.checkpointing.migration.plan import STAGING_DIR, Plan, is_alias_of
from spectramr.infrastructure.checkpointing.select import CONVERSION_JOURNAL as JOURNAL

#: 2 adds each staged file's sha256 and the run's format.
_VERSION = 2


class JournalError(RuntimeError):
    """A journal step cannot be applied without risking a file it does not own."""


def _rel(path: Path, ck: Path) -> str:
    return str(path.relative_to(ck))


def build_steps(
    plan: Plan,
    staged: list[tuple[Path, Path, str]],
    removed: list[Path],
    ck: Path,
    digests: dict[Path, str],
) -> list[dict[str, Any]]:
    """The ordered steps for ``(staged, target, role)`` triples and the sources to retire."""
    replaced = {target for _temp, target, _role in staged if target in plan.aliases}
    ordered = sorted(staged, key=lambda s: s[2] == "best")
    steps: list[dict[str, Any]] = [
        {
            "op": "publish",
            "staged": _rel(temp, ck),
            "target": _rel(target, ck),
            "legacy": f"checkpoint_{target.name}" if target in replaced else None,
            "sha256": digests[target],
        }
        for temp, target, _role in ordered
    ]
    latest = {path.parent: tag for path, tag in plan.latest_rewrites}
    for root in plan.engine_roots:
        steps += [
            {"op": "tag", "old": _rel(old, ck), "new": _rel(new, ck)}
            for old, new in plan.tag_renames
            if old.parent == root
        ]
        if root in latest:
            steps.append({"op": "latest", "path": _rel(root / "latest", ck), "tag": latest[root]})
    steps += [
        {"op": "unlink", "path": _rel(a, ck), "alias_of": f"checkpoint_{a.name}"}
        for a in plan.aliases
        if a not in replaced
    ]
    steps += [{"op": "unlink", "path": _rel(p, ck)} for p in removed + plan.leftovers]
    return steps


def write_journal(ck: Path, steps: list[dict[str, Any]], *, fmt: str) -> Path:
    path, temp = ck / JOURNAL, ck / f"{JOURNAL}.tmp"
    with temp.open("w") as handle:
        json.dump({"version": _VERSION, "format": fmt, "steps": steps}, handle, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return path


def _check(step: dict[str, Any], ck: Path) -> None:
    """Raise if ``step`` could only be applied over a file it does not own."""
    if step["op"] == "publish":
        staged, target = ck / step["staged"], ck / step["target"]
        if not staged.exists():
            # Done only if the target is byte-for-byte what was staged: a copy alias or
            # a file a resumed run wrote would otherwise pass, and the sweep would then
            # delete the legacy source whose conversion never landed.
            published = target.is_file() and not target.is_symlink()
            if not (published and sha256_of(target) == step["sha256"]):
                raise JournalError(
                    f"{step['target']}: its staged file is missing and the file at the "
                    "target is not the one this conversion staged, so the conversion "
                    "cannot be completed safely."
                )
        elif sha256_of(staged) != step["sha256"]:
            raise JournalError(
                f"{step['staged']} changed since it was verified"
            )
        elif target.is_symlink() or target.exists():
            legacy = step["legacy"]
            if not (legacy and is_alias_of(target, ck / legacy)):
                raise JournalError(
                    f"{step['target']} exists and is not the alias this conversion replaces "
                    "(a newer file?); it is left as is"
                )
    elif step["op"] == "tag":
        old, new = ck / step["old"], ck / step["new"]
        if old.is_dir() == new.is_dir():
            raise JournalError(f"tag {step['old']} -> {step['new']}: both or neither exist")


def _publish(step: dict[str, Any], ck: Path) -> None:
    staged, target = ck / step["staged"], ck / step["target"]
    if not staged.exists():
        return
    if target.is_symlink() or target.exists():
        target.unlink()  # the alias, as _check established
    staged.rename(target)


def _tag(step: dict[str, Any], ck: Path) -> None:
    old, new = ck / step["old"], ck / step["new"]
    if old.is_dir():
        old.rename(new)


def _latest(step: dict[str, Any], ck: Path) -> None:
    latest = ck / step["path"]
    if not latest.is_file() or latest.read_text().strip() != step["tag"]:
        # DeepSpeed writes ``latest`` without a newline; replaced atomically.
        temp = latest.with_name("latest.converting")
        temp.write_text(step["tag"])
        os.replace(temp, latest)


def _unlink(step: dict[str, Any], ck: Path) -> None:
    path = ck / step["path"]
    alias_of = step.get("alias_of")
    legacy = ck / alias_of if alias_of else None
    dangling = path.is_symlink() and not path.exists()
    if legacy is None or dangling or is_alias_of(path, legacy):
        path.unlink(missing_ok=True)


#: The effect of each journal ``op``; every one is a no-op when already in place.
_APPLY: dict[str, Callable[[dict[str, Any], Path], None]] = {
    "publish": _publish,
    "tag": _tag,
    "latest": _latest,
    "unlink": _unlink,
}


def apply_step(step: dict[str, Any], ck: Path) -> None:
    """Apply one step; a step whose effect is already in place is a no-op."""
    op = step["op"]
    if op not in _APPLY:
        raise JournalError(f"unknown journal step {op!r}")
    _APPLY[op](step, ck)


def _load(path: Path) -> dict[str, Any]:
    try:
        journal = json.loads(path.read_text())
        if journal["version"] != _VERSION or not isinstance(journal["steps"], list):
            raise ValueError(f"version {journal['version']!r}, expected {_VERSION}")
        journal["format"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise JournalError(
            f"{path} is unreadable or incomplete ({type(exc).__name__}: {exc})"
        ) from None
    return journal


def _differs(step: dict[str, Any], ck: Path) -> str | None:
    """How a publish target differs from the journal's record, or ``None`` if it matches."""
    target = ck / step["target"]
    staged = "a staged copy is present" if (ck / step["staged"]).exists() else "no staged copy"
    if target.is_symlink():
        return f"{step['target']} (a symlink, not the converted file; {staged})"
    if not target.exists():
        return f"{step['target']} (missing; {staged})"
    if sha256_of(target) != step["sha256"]:
        return f"{step['target']} (sha256 differs from the journal; {staged})"
    return None


def refusal_inventory(ck: Path, journal: dict[str, Any] | None) -> str:
    """What a refusal leaves on disk (N2): an inventory, never a recovery procedure.

    The roll-forward reaches every state a crash can leave, so a refusal means another
    writer touched the run mid-conversion; what to do then needs a person, and a
    prescribed recipe twice proved wrong when followed literally.
    """
    from spectramr.infrastructure.checkpointing.select import pre_v1_names

    staging = ck / STAGING_DIR
    staged = sorted(p.name for p in staging.iterdir()) if staging.is_dir() else []
    if journal is None:
        fmt, differing = "unknown (the journal is unreadable)", ["unknown (the journal is unreadable)"]
    else:
        fmt = journal["format"]
        publish = [step for step in journal["steps"] if step["op"] == "publish"]
        differing = [d for step in publish if (d := _differs(step, ck))] or ["none"]
    legacy = pre_v1_names(ck.parent)
    return (
        "Nothing was changed and nothing was deleted. Do not remove the journal: it is "
        "the only record of what this conversion staged and published. Inventory: "
        f"journal: {ck / JOURNAL}; format recorded: {fmt}; staging files in {staging}: "
        f"{', '.join(staged) or 'none'}; targets that differ from the journal: "
        f"{'; '.join(differing)}; legacy sources remaining: {', '.join(legacy) or 'none'}. "
        "A conversion refuses like this only when another writer touched the run while it "
        "was converting; see docs/checkpointing.rst."
    )


def run_journal(ck: Path, *, fmt: str) -> int:
    """Check, then apply every step of the journal under ``ck``; returns the step count."""
    path = ck / JOURNAL
    journal = None
    try:
        journal = _load(path)
        if journal["format"] != fmt:
            raise JournalError(
                f"{path} records a pending conversion to {journal['format']}; rerun with "
                f"--format {journal['format']} to finish it."
            )
        steps = journal["steps"]
        for step in steps:
            _check(step, ck)
    except JournalError as exc:
        raise JournalError(f"{exc} {refusal_inventory(ck, journal)}") from None
    for step in steps:
        apply_step(step, ck)
    shutil.rmtree(ck / STAGING_DIR, ignore_errors=True)  # the codec's orphan temps too
    path.unlink()
    return len(steps)
