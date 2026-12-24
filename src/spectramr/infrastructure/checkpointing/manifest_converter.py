"""The schema 1 -> 2 converter for a run directory.

Each schema-1 file is rewritten in place: the fingerprint and git sha move from ``meta`` into the
manifest, which is synthesized from the file and the run's ``provenance.json`` where the file
holds none (``migration.to_v2``). Staging, read-back and sealing are the pre-1.0 converter's
helpers; the roll-forward journal is ``migration.journal_v2``. Each original is discarded once its
staged replacement has read back equal (irreversible), or kept under ``checkpoints/.schema1/``
with ``archive=True``. The CLI is
``scripts/migrations/convert_checkpoints_v2.py``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.checkpointing.migration import journal_v2
from spectramr.infrastructure.checkpointing.migration.commit import (
    assert_same,
    seal,
    sha256_of,
    stage_and_verify,
)
from spectramr.infrastructure.checkpointing.migration.plan import STAGING_DIR
from spectramr.infrastructure.checkpointing.migration.to_v2 import (
    read_facts,
    read_raw,
    upgrade_state,
)
from spectramr.infrastructure.checkpointing.payload import CONVERTER, SCHEMA_VERSION
from spectramr.infrastructure.checkpointing.select import (
    CONVERSION_JOURNAL,
    CONVERSION_JOURNAL_V2,
    pre_v1_names,
)


@dataclass(frozen=True)
class ConversionReport:
    run_dir: Path
    converted: tuple[str, ...]  # checkpoint files rewritten as schema 2
    skipped: tuple[str, ...]  # files already at version >= 2
    recovered: dict[str, str]  # field -> source (provenance.json, the file's own meta)
    defaulted: tuple[str, ...]  # fields stamped "defaulted"


def _refuse_pre_1_0(run_dir: Path, ck: Path) -> None:
    if legacy := pre_v1_names(run_dir):
        raise ValueError(
            f"{run_dir} holds pre-1.0 file(s) {legacy[:3]}; convert them first, which writes "
            f"schema 2 directly: python {CONVERTER} {run_dir}"
        )
    if (ck / CONVERSION_JOURNAL).is_file():
        raise ValueError(f"{run_dir}: a pre-1.0 conversion is half-published; finish it with {CONVERTER}")


def _classify(run_dir: Path) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    """The schema-1 files (path, raw state) and the names already at schema >= 2."""
    old: list[tuple[Path, dict[str, Any]]] = []
    done: list[str] = []
    for entry in CheckpointLayout.for_run(run_dir).entries():
        state = read_raw(entry.path)
        meta = state.get("meta") if isinstance(state, dict) else None
        version = meta.get("schema_version") if isinstance(meta, dict) else None
        if version == 1:
            old.append((entry.path, state))
        elif isinstance(version, int) and version >= SCHEMA_VERSION:
            done.append(entry.path.name)
        else:
            raise ValueError(
                f"{entry.path}: schema_version {version!r} is neither 1 nor {SCHEMA_VERSION}; "
                f"nothing was converted (pre-1.0 files: python {CONVERTER} {run_dir})"
            )
    return old, done


def _fingerprints(old: list[tuple[Path, dict[str, Any]]]) -> set[str]:
    out: set[str] = set()
    for _path, state in old:
        meta = state["meta"]
        held = (meta.get("manifest") or {}).get("run", {}).get("config_fingerprint")
        out |= {v for v in (meta.get("config_fingerprint"), held) if isinstance(v, str)}
    return out


def _finish_pending(run_dir: Path, ck: Path, *, dry_run: bool) -> ConversionReport:
    steps = json.loads((ck / CONVERSION_JOURNAL_V2).read_text())["steps"]
    names = tuple(Path(s["target"]).name for s in steps)
    if not dry_run:
        journal_v2.run_journal(ck)
    return ConversionReport(run_dir, names, (), {}, ())


def convert_v1_to_v2(
    run_dir: Path, *, dry_run: bool = False, archive: bool = False
) -> ConversionReport:
    """Rewrite every schema-1 checkpoint of ``run_dir`` as schema 2; a rerun finds nothing to do.

    Refuses, before writing anything, pre-1.0 files, files that disagree on
    ``config_fingerprint`` (with each other or with ``provenance.json``) and unknown meta keys.
    A schema-2 file is skipped untouched. A crashed conversion is finished by calling this again.
    """
    run_dir = Path(run_dir)
    ck = CheckpointLayout.for_run(run_dir).directory
    if (ck / CONVERSION_JOURNAL_V2).is_file():
        return _finish_pending(run_dir, ck, dry_run=dry_run)
    _refuse_pre_1_0(run_dir, ck)
    old, done = _classify(run_dir)
    prints = _fingerprints(old)
    if len(prints) > 1:
        raise ValueError(
            f"{run_dir}: the files disagree on config_fingerprint {sorted(prints)}; they belong "
            "to different runs, so nothing was converted"
        )
    facts = read_facts(run_dir, next(iter(prints), None))
    jobs: list[tuple[dict[str, Any], Path]] = []
    recovered: dict[str, str] = {}
    defaulted: set[str] = set()
    for path, state in old:
        new, rec, dflt = upgrade_state(state, facts, source=str(path), run_dir=run_dir)
        # Only meta changes: every other part must be the stored object, tensor for tensor.
        assert_same(
            {k: v for k, v in state.items() if k != "meta"},
            {k: v for k, v in new.items() if k != "meta"},
            f"{path.name} parts",
        )
        jobs.append((new, path))
        recovered.update(rec)
        defaulted.update(dflt)
    report = ConversionReport(
        run_dir, tuple(p.name for p, _ in old), tuple(done), recovered, tuple(sorted(defaulted))
    )
    if dry_run or not jobs:
        return report
    if (ck / STAGING_DIR).exists():  # a crashed earlier attempt's unverified files
        shutil.rmtree(ck / STAGING_DIR)
    originals = {path: sha256_of(path) for path, _ in old}
    staged = stage_and_verify(jobs)
    digests = seal(staged)
    steps = journal_v2.build_steps(staged, originals, digests, ck, archive=archive)
    journal_v2.write_journal(ck, steps)
    journal_v2.run_journal(ck)
    for _state, path in jobs:  # the published file must read back as schema 2
        codecs.read(path)
    return report


__all__ = ["ConversionReport", "convert_v1_to_v2"]
