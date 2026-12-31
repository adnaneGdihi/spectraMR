"""Manifest v1, the one manifest schema: ``spectramr_io`` reads, validates, scans and splits it.

spectraMR never parses a manifest itself. Every read is ``spectramr_io.load_index`` (split while reading)
or ``spectramr_io.manifest_read`` (a whole manifest); this module turns the crate's record
columns into the loader's record dicts and names the knob and the path in every refusal. A
``.pkl``, a manifest of another ``manifest_version`` and a missing file are refused here or by
the crate, with the knob that named them.

Cost: host-side, once per loader build: one crate call and one pass over the record columns.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.core.native_extension import extension_for
from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.splits.strategy_table import pre_split_indices

__all__ = [
    "REGENERATE",
    "WHOLE",
    "ManifestAbsentError",
    "ManifestRead",
    "ManifestRefusedError",
    "V1Index",
    "load_v1",
    "read_v1",
    "require_manifest",
    "write_v1",
]

#: The one command that writes v1 manifests (a dev tool, a thin driver over the crate).
REGENERATE = "python tools/manifest/regenerate_manifests.py"
#: The strategy that reads a manifest whole: every record on the train side.
WHOLE: dict[str, Any] = pre_split_indices([])

Record = dict[str, Any]


class ManifestRefusedError(ValueError):
    """A manifest the loader does not read: missing, a pickle, or not manifest v1."""


class ManifestAbsentError(ManifestRefusedError):
    """The declared manifest file, or the directory a profile scans, is not on this host."""


def _crate() -> Any:
    return extension_for("manifest v1 (data.source manifests)", ("load_index", "manifest_read"))


def require_manifest(path: str | Path, *, knob: str) -> Path:
    """``path`` resolved on this host, or :class:`ManifestRefusedError` naming ``knob`` and ``path``."""
    raw = str(path)
    resolved = Path(PathResolver.resolve(raw, must_exist=False))
    if resolved.suffix == ".pkl":
        raise ManifestRefusedError(
            f"{knob}={raw!r} is a pickle manifest, which is refused: only manifest v1 (JSON, "
            f'manifest_version "1") is read. Regenerate it with {REGENERATE}.'
        )
    if not resolved.is_file():
        nex = re.fullmatch(r"(?P<profile>.+)_nex(?P<n>\d+)", resolved.stem)
        hint = (
            f" It is a repetition-filtered manifest: {REGENERATE} --profile {nex['profile']} "
            f"--root <tree> --min-reps {nex['n']} writes it."
            if nex
            else ""
        )
        raise ManifestAbsentError(
            f"{knob}={raw!r} does not exist on this host ({resolved}). An arm whose manifest is "
            f"absent is refused; write the v1 manifest with {REGENERATE} and point {knob} at it."
            + hint
        )
    return resolved


def _refused(knob: str, source: Path | str, exc: Exception) -> ManifestRefusedError:
    return ManifestRefusedError(f"{knob}={str(source)!r} is not a readable manifest v1: {exc}")


#: Crate record column -> loader record key, for the columns copied unchanged.
_PLAIN = {
    "id": "manifest_id",
    "subject_id": "subject_id",
    "contrast": "contrast",
    "session": "session",
    "repetition": "repetition",
    "slice": "slice",
    "n_slices": "n_slices",
    "target_contrast": "target_contrast",
    "pairing_status": "pairing_status",
    "split_hint": "split_hint",
    "field_strength": "field_strength",
    "qc": "qc",
    "volume": "volume",
    "target_volume": "target_volume",
}
#: Crate record column -> loader record key, for the paths joined onto the manifest root.
_PATHS = {"path": "primary_path", "target_path": "target_path", "coil_map_path": "sensitivity_path"}


def _stem(path: str) -> str:
    # pathlib's stem rule (a leading or trailing dot is not a suffix) without building a Path.
    name = posixpath.basename(path)
    dot = name.rfind(".")
    return name[:dot] if 0 < dot < len(name) - 1 else name


def _file_ids(records: list[Record]) -> None:
    """Names each record that is one volume of a DICOM folder after its manifest id (path and volume).

    Folder names repeat between subjects, and a folder may hold several volumes.
    """
    named = [r for r in records if "volume" in r]
    for r in named:
        r["file_id"] = re.sub(r"[^\w.+-]+", "_", str(r["manifest_id"])).strip("_")
    twice = [k for k, n in Counter(r["file_id"] for r in named).items() if n > 1]
    if twice:
        raise ValueError(f"records with different ids would share the file id {twice[0]!r}")


def records_from_columns(columns: Mapping[str, list[Any]], root: str | Path) -> list[Record]:
    """The loader's records from the crate's ``{column: [value | None, ...]}`` table.

    ``path`` becomes ``primary_path`` (and stays as ``relative_path``) and ``file_id`` its stem (a
    DICOM volume's is its manifest id); ``target_path`` and
    ``coil_map_path`` (as ``sensitivity_path``) are joined onto ``root``; ``site`` fills
    ``metadata.site``, the one place the site resolver reads.

    Raises:
        ValueError: a column's length differs from ``path``'s, or two DICOM volumes share a file id.
    """
    rel = columns["path"]
    n = len(rel)

    def column(name: str) -> list[Any] | None:
        values = columns.get(name)
        if values is not None and len(values) != n:
            raise ValueError(f"crate column {name!r} has {len(values)} values for {n} records")
        return values

    plain = [(key, v) for col, key in _PLAIN.items() if (v := column(col)) is not None]
    paths = [(key, v) for col, key in _PATHS.items() if (v := column(col)) is not None]
    site = column("site")
    prefix = str(Path(root))
    prefix = "" if prefix == "." else prefix.rstrip("/") + "/"
    out: list[Record] = []
    for i in range(n):
        rec: Record = {key: v[i] for key, v in plain if v[i] is not None}
        for key, v in paths:
            if v[i] is not None:
                rec[key] = prefix + v[i]
        if site is not None and site[i] is not None:
            rec["metadata"] = {"site": site[i]}
        # The manifest's own relative path: what records_digest keys a test set on, root-free.
        rec["relative_path"] = rel[i]
        rec["file_id"] = _stem(rec["primary_path"])
        out.append(rec)
    _file_ids(out)
    return out


@dataclass(frozen=True)
class V1Index:
    """One crate read: the records, the sides as indices into them, and the crate's provenance.

    ``provenance`` is the crate's dict (``source_path``, ``manifest_digest``, ``records_digest``,
    ``seed``, ``strategy``, ``select``, ``naming``, ``crate_version``, ...) plus
    ``generated_filter``, the manifest's ``generated.filter`` block (``None`` for an uncut one).
    """

    records: list[Record]
    train: list[int]
    val: list[int]
    test: list[int]
    #: The few-shot subjects the crate drew on train (``select``), sorted; empty without a draw.
    few_shot: list[str]
    provenance: dict[str, Any]

    def sides(self) -> tuple[list[Record], list[Record], list[Record]]:
        return tuple([self.records[i] for i in idx] for idx in (self.train, self.val, self.test))


def load_v1(
    source: str | Path,
    *,
    knob: str,
    strategy: Mapping[str, Any],
    seed: int,
    naming: str,
    select: Mapping[str, Any] | None = None,
    profile: str | None = None,
) -> V1Index:
    """Split ``source`` (a v1 manifest, or a directory scanned as ``profile``) with the crate.

    ``select`` (``site_split_apply.side_select``) is the few-shot draw and the subject caps,
    applied by the crate after the strategy in the same call. ``naming`` is the crate's rule for
    reading a patient off a file name (``declared_subjects.naming_for``).

    Raises:
        ManifestAbsentError: the manifest file or the scanned directory is not on this host.
        ManifestRefusedError: the manifest is a pickle, not v1, or fails the strict read; the
            directory has no profile the crate knows; ``naming`` is unknown, or (``"m4raw"``) a
            record's name names no patient or disagrees with its subject field.
    """
    if profile is None:
        source = require_manifest(source, knob=knob)
    elif not Path(source).is_dir():
        raise ManifestAbsentError(
            f"{knob}={str(source)!r} is not a directory on this host, so profile {profile!r} "
            "has nothing to scan."
        )
    try:
        out = _crate().load_index(
            str(source),
            dict(strategy),
            int(seed),
            None if select is None else dict(select),
            profile=profile,
            naming=naming,
        )
    except (ValueError, OSError) as exc:
        raise _refused(knob, source, exc) from exc
    return V1Index(
        records=records_from_columns(out["records"], out["root"]),
        train=[int(i) for i in out["train"]],
        val=[int(i) for i in out["val"]],
        test=[int(i) for i in out["test"]],
        few_shot=list(out["few_shot_subjects"]),
        provenance={**out["provenance"], "generated_filter": out["generated"].get("filter")},
    )


@dataclass(frozen=True)
class ManifestRead:
    """A whole v1 manifest: its records and the directory their paths start from."""

    records: list[Record]
    root: Path


def read_v1(source: str | Path, *, knob: str) -> ManifestRead:
    """Every record of the v1 manifest at ``source``, unsplit (a test or calibration manifest)."""
    path = require_manifest(source, knob=knob)
    try:
        out = _crate().manifest_read(str(path))
    except (ValueError, OSError) as exc:
        raise _refused(knob, path, exc) from exc
    return ManifestRead(records_from_columns(out["records"], out["root"]), Path(out["root"]))


def write_v1(builder: str, root: str | Path, profile: str, rows: list[Record], out: str | Path) -> Path:
    """Write the v1 manifest of ``rows`` (paths relative to ``root``) to ``out`` with the crate's
    ``builder``: ``manifest_from_files`` (a file list) or ``manifest_from_pairs`` (input/target pairs).

    Raises:
        ValueError: the crate refuses a row (an unknown key, a target column in a file list, a
            duplicate, a missing file, a target used twice, a pair onto itself) or the profile.
    """
    crate = extension_for("manifest v1 builders (file lists, synthesised pairs)", (builder,))
    getattr(crate, builder)(str(root), profile, rows, out=str(out))
    return Path(out)
