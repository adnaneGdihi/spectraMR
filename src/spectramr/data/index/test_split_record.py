"""``test_split.json``: which held-out test set a run was trained without, so later runs match it.

Two routes name a test set. An arm with ``data.source.test_index_path`` names it by file; the
record pins that file's digest and subjects, so a regenerated manifest cannot change the test
set unnoticed. An arm whose test set is carved from a manifest by the config (``split.type``
random / loso_subject / subjects, or a pool's split_hint test side) records the recipe, the carved
subjects and, for a seeded shuffle, its seed.
The first run writes the record into its run directory; every later run on that directory
(``infer --test-split``, a validate-only re-score, a resume) re-derives it and raises if it
differs, so the numbers it reports are on the subjects the run was trained without.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spectramr.core.run_artifacts import trained_run_of
from spectramr.data.index.manifest_v1 import ManifestRefusedError, read_v1
from spectramr.data.splits.split_guard import records_digest
from spectramr.data.splits.split_provenance import SplitProvenance
from spectramr.data.splits.split_utils import record_split_key

TEST_SPLIT_RECORD = "test_split.json"
#: The shape of a record this module writes. A stored record without ``record_version`` is the
#: legacy shape (seed ``None``), verified on its subjects and digests only; one at this version
#: is also verified on its ``seed``.
RECORD_VERSION = 2
_SHUFFLE = "seeded subject-grouped shuffle: test_split of the subjects, then validation_fraction"
#: How each ``(route, strategy)`` partition that carves a test side drew it; an unlisted one carves
#: none. ``random`` (and ``auto`` on the config-owned route) is the crate's seeded shuffle of the
#: subjects; ``loso_subject`` and ``subjects`` take the subjects the config names.
_CARVED_TEST_ORDER = {
    ("config_owned", "random"): _SHUFFLE,
    ("config_owned", "auto"): _SHUFFLE,
    ("config_owned", "loso_subject"): "the subjects the config names (loso_subject)",
    ("config_owned", "subjects"): "the subjects the config names (split.test_subjects)",
    ("manifest", "manifest"): "the manifest's split_hint test side",
    ("manifest", "random"): _SHUFFLE,
}
MANIFEST_NAMED = "manifest_named"


def derived_test_split_record(
    data: Any, provenance: SplitProvenance | None
) -> dict[str, Any] | None:
    """The record of the arm's held-out test set, or ``None`` when it declares none.

    A ``data.source.test_index_path`` is recorded by digest and subjects. Otherwise the partition
    of ``provenance`` (``DataPipelineDirector.split_provenance``) is recorded when its test set is
    config-owned, a pool manifest's ``split_hint`` test side or a seeded carve of a pool manifest,
    and non-empty; ``seed`` is the partition's seed when it drew a shuffle, else ``None``.

    Raises:
        ValueError: The declared test manifest is missing or holds no record list.
    """
    test_index_path = getattr(data.source, "test_index_path", None)
    if test_index_path:
        return _manifest_named_record(str(test_index_path))
    part = provenance.partition if provenance is not None else None
    if part is None:
        return None
    order = _CARVED_TEST_ORDER.get((part.route, part.strategy))
    if order is None:
        return None
    test_ids = list(part.subjects.get("test") or [])
    if not test_ids:
        return None
    split = data.split
    return {
        "record_version": RECORD_VERSION,
        "strategy": part.strategy,
        "seed": part.seed,
        "order": order,
        "validation_fraction": float(split.validation_fraction),
        "test_fraction": float(data.test_split) if data.enable_test_split else 0.0,
        "holdout_subject": split.holdout_subject,
        "loso_fold": split.loso_fold,
        "test_subjects_declared": list(split.test_subjects or []),
        "manifest_path": str(data.source.paired_manifest_path or data.source.index_path),
        "manifest_digest": part.manifest_digest,
        "test_subjects": sorted(test_ids),
    }


def _manifest_named_record(test_index_path: str) -> dict[str, Any]:
    # Read as the test pass's loader reads it (manifest v1, through the crate), so the digest is
    # of the records it serves.
    try:
        records = read_v1(test_index_path, knob="data.source.test_index_path").records
    except ManifestRefusedError as exc:
        raise ValueError(
            f"{exc}: the arm declares a held-out test set that cannot be recorded or scored."
        ) from exc
    return {
        "record_version": RECORD_VERSION,
        "route": MANIFEST_NAMED,
        "test_index_path": test_index_path,
        "test_records_sha256": records_digest(records),
        "test_subjects": sorted({record_split_key(r) for r in records}),
        "n_records": len(records),
    }


def write_or_verify_test_split(run_dir: Path, record: dict[str, Any] | None) -> None:
    """Write ``record`` on the first run; on any later run, raise if the test set changed.

    A campaign inference run writes into ``<arm>/inference/`` or its ``reverse_*`` child; its
    partition is verified against the training run's record in ``<arm>/``, which must exist for a
    config-owned partition. A manifest-named set trained before it was recorded has none, so the inference run's own
    record is written on the first pass and verified on every later one.

    Raises:
        ValueError: The run directory's recorded test subjects or manifest digest differ from
            the ones this run derived, or an inference run finds no training record.
    """
    if record is None:
        return
    run_dir = Path(run_dir)
    path = run_dir / TEST_SPLIT_RECORD
    if (arm := trained_run_of(run_dir)) is not None:
        trained = arm / TEST_SPLIT_RECORD
        if not trained.is_file() and record.get("route") == MANIFEST_NAMED:
            trained = path
            if not trained.is_file():
                path.write_text(json.dumps(record, indent=2, sort_keys=True))
                return
        if not trained.is_file():
            raise ValueError(
                f"{trained} is missing: the training run recorded no test partition, so this "
                "inference run cannot show it grades the subjects the arm was trained without."
            )
        _verify(trained, record)
        path.write_text(json.dumps(record, indent=2, sort_keys=True))
        return
    if not path.is_file():
        path.write_text(json.dumps(record, indent=2, sort_keys=True))
        return
    _verify(path, record)


def _verify(path: Path, record: dict[str, Any]) -> None:
    stored = json.loads(path.read_text())
    keys = ["test_subjects", "manifest_digest", "test_records_sha256"]
    if stored.get("record_version") is not None:
        # A legacy record carries no version and stamped no seed; its subjects pin its test set.
        keys.append("seed")
    for key in keys:
        if key in record and stored.get(key) != record[key]:
            raise ValueError(
                f"{path}: the recorded {key} differs from the one this run derived "
                f"({stored.get(key)!r} vs {record[key]!r}). The test set is not the one this run "
                "was trained without; restore the manifest and split settings it recorded."
            )


__all__ = [
    "MANIFEST_NAMED",
    "RECORD_VERSION",
    "TEST_SPLIT_RECORD",
    "derived_test_split_record",
    "write_or_verify_test_split",
]
