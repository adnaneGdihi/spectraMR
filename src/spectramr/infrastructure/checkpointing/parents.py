"""Parent checkpoints of a training run, stamped into ``manifest.lifecycle.parents``.

A fine-tune names its parent in ``model.checkpoint_path`` and a resume names the file it
continues; both are read ONCE per run, here, host-side. The sha256 of the file and its
manifest are cached by (path, size, mtime), so a save never re-hashes. A parent written
before the manifest is refused (a parent must carry one).
"""

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.manifest import (
    Manifest,
    ParentRef,
    require_manifest,
)
from spectramr.infrastructure.checkpointing.ref import CheckpointRef, resolve

_CHUNK = 1 << 20


def _key(ref: CheckpointRef) -> tuple[str, int, int]:
    path = resolve(ref)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=8)
def _read(path: str, size: int, mtime_ns: int) -> tuple[ParentRef, Manifest]:
    del size, mtime_ns  # cache-key only: a rewritten file is a different parent
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    manifest = require_manifest(codecs.read(path)["meta"], context="resume")
    ref: ParentRef = {
        "run_id": manifest["run"]["run_id"],
        "config_fingerprint": manifest["run"]["config_fingerprint"],
        "file_sha256": digest.hexdigest(),
    }
    return ref, manifest


def read_parent(ref: CheckpointRef) -> tuple[ParentRef, Manifest]:
    """The parent entry and the parent's manifest, one file read per distinct file."""
    return _read(*_key(ref))


def stamp_parents(
    manifest: Manifest | None, *, finetune: CheckpointRef | None, resumed: str | Path | None
) -> Manifest | None:
    """``manifest`` whose ``lifecycle.parents`` lists the files this run descends from.

    A resume collapses: it inherits the resumed file's own parents and does NOT add the
    resumed file, so a requeue chain never grows. ``finetune`` is added once, by sha256.
    """
    if manifest is None or "lifecycle" not in manifest:
        return manifest
    parents: list[ParentRef] = []

    def add(entries: Sequence[ParentRef]) -> None:
        parents.extend(
            e for e in entries if e["file_sha256"] not in {p["file_sha256"] for p in parents}
        )

    if resumed:
        parent_manifest = read_parent(resumed)[1]
        add(parent_manifest.get("lifecycle", {}).get("parents", []))
    if finetune:
        add([read_parent(finetune)[0]])
    return {**manifest, "lifecycle": {**manifest["lifecycle"], "parents": parents}}  # type: ignore[typeddict-item]


__all__ = ["read_parent", "stamp_parents"]
