"""A schema-1 or pre-1.0 file's meta as a schema-2 manifest, from what the run recorded.

Never probes the machine doing the conversion: every value comes from the file's own meta, the
manifest it already holds or the run's ``provenance.json``. What none of them holds is stamped
``DEFAULTED`` and named in ``manifest["converted"]["defaulted"]``, never left out or guessed.
Host-side, once per file; the tensors of a state are not touched.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.codecs._registry import codec_for
from spectramr.infrastructure.checkpointing.layout import validate_format
from spectramr.infrastructure.checkpointing.manifest import (
    DECLARED_NONE,
    DEFAULTED,
    UNKNOWN_MARKERS,
    UNRESOLVED,
    Manifest,
)
from spectramr.infrastructure.checkpointing.payload import CONVERTER_V2, META_KEYS, SCHEMA_VERSION

PROVENANCE = "provenance.json"
#: What a schema-1 meta could hold: schema 2's keys plus the two the manifest now owns.
V1_META_KEYS: frozenset[str] = META_KEYS | {"config_fingerprint", "git_sha"}


def read_raw(path: Path) -> Any:
    """The file's state as stored, without ``payload.validate`` (a schema-1 file would be refused)."""
    return codec_for(validate_format(path.suffix.removeprefix("."))).read(path)


def _load(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def read_facts(run_dir: Path, fingerprint: str | None = None) -> dict[str, Any]:
    """The run's provenance record, or ``{}`` when there is none.

    Every launch rewrites ``provenance.json``, so after a later launch it describes that launch;
    the per-launch ``provenance_run_*.json`` whose ``config_sha256`` equals ``fingerprint`` is
    the record of the launch that wrote the file, and wins when there is one.
    """
    if fingerprint is not None:
        for path in sorted(run_dir.glob("provenance_run_*.json")):
            if (record := _load(path)).get("config_sha256") == fingerprint:
                return record
    return _load(run_dir / PROVENANCE)


def _marker_paths(node: Any, where: str = "") -> list[str]:
    if isinstance(node, Mapping):
        return [p for k, v in node.items() for p in _marker_paths(v, f"{where}.{k}".lstrip("."))]
    if isinstance(node, list | tuple):
        return [p for i, v in enumerate(node) for p in _marker_paths(v, f"{where}[{i}]")]
    return [where] if isinstance(node, str) and node in UNKNOWN_MARKERS else []


def _agree(name: str, recorded: Any, other: Any, other_name: str, source: str) -> None:
    if isinstance(recorded, str) and isinstance(other, str) and recorded != other:
        raise ValueError(
            f"{source}: config_fingerprint {recorded!r} disagrees with {other_name} {other!r}; "
            "the file and the run it came from describe different configs, so nothing was converted"
        )


def _synthesize(
    meta: Mapping[str, Any], facts: Mapping[str, Any], *, source: str, version_recorded: bool
) -> tuple[Manifest, dict[str, str], list[str]]:
    recovered: dict[str, str] = {}
    defaulted: list[str] = []

    def take(field: str, value: Any, origin: str) -> Any:
        if value is None:
            defaulted.append(field)
            return DEFAULTED
        recovered[field] = origin
        return value

    git = facts.get("git") if isinstance(facts.get("git"), Mapping) else {}
    env = facts.get("env") if isinstance(facts.get("env"), Mapping) else {}
    torch_env = env.get("torch") if isinstance(env.get("torch"), Mapping) else {}
    known_git = bool(git.get("available", "sha" in git))
    fingerprint = meta.get("config_fingerprint")
    _agree("config_fingerprint", fingerprint, facts.get("config_sha256"), PROVENANCE, source)
    if fingerprint is not None:
        origin = "meta.config_fingerprint"
    else:
        fingerprint, origin = facts.get("config_sha256"), f"{PROVENANCE}:config_sha256"
    versions = {
        "spectramr": meta.get("spectramr_version") if version_recorded else None,
        "torch": torch_env.get("version"),
        "python": env.get("python"),
        "cuda_compiled": (
            str(torch_env.get("cuda_compiled") or "none") if "version" in torch_env else None
        ),
    }
    run = {
        "config_fingerprint": take("config_fingerprint", fingerprint, origin),
        "git_sha": take(
            "git_sha",
            (git.get("sha") if known_git else None) or meta.get("git_sha"),
            f"{PROVENANCE}:git.sha",
        ),
        "git_dirty": take(
            "git_dirty", git.get("dirty") if known_git else None, f"{PROVENANCE}:git.dirty"
        ),
        "seed": take("seed", facts.get("seed"), f"{PROVENANCE}:seed"),
        "run_id": take("run_id", facts.get("run_id"), f"{PROVENANCE}:run_id"),
    }
    library = {}
    for name, value in versions.items():
        if value is None:
            defaulted.append(f"library_versions.{name}")
        library[name] = DEFAULTED if value is None else str(value)
    if any(v != DEFAULTED for v in library.values()):
        recovered["library_versions"] = "meta.spectramr_version, " + f"{PROVENANCE}:env"
    run["library_versions"] = library
    # The data facts have no recorded source in either envelope; prior_hash is true of every pre-D1 run.
    defaulted += [
        "split_hashes",
        "split_identity",
        "normalization",
        "complex_convention",
        "lifecycle",
    ]
    manifest: dict[str, Any] = {
        "run": run,
        "data": {
            "split_hashes": {"*": DEFAULTED},
            "split_identity": DEFAULTED,
            "prior_hash": DECLARED_NONE,
            "normalization": {"*": DEFAULTED},
            "complex_convention": DEFAULTED,
        },
    }
    return manifest, recovered, defaulted  # type: ignore[return-value]


def _resolve_stage(manifest: dict[str, Any], run_dir: Path | None) -> dict[str, Any]:
    """Fill an ``unresolved`` lifecycle stage from the launch's own resolved config, if it resolves."""
    lifecycle = manifest.get("lifecycle")
    run_id = manifest["run"].get("run_id")
    if (
        run_dir is None
        or not lifecycle
        or lifecycle.get("stage") != UNRESOLVED
        or run_id in (None, DEFAULTED)
    ):
        return manifest
    config = _load(run_dir / f"resolved_config_run_{run_id}.json")
    if not config:
        return manifest
    from spectramr.infrastructure.training.lifecycle_stage import lifecycle_stage_of

    try:
        stage = lifecycle_stage_of(config)
    except Exception:  # an unknown or unannotated strategy leaves the stage unresolved
        return manifest
    if stage is None:
        return manifest
    return {**manifest, "lifecycle": {**lifecycle, "stage": str(stage.value)}}


def synthesize_manifest(
    meta: Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    source: str,
    from_schema: int,
    run_dir: Path | None = None,
) -> tuple[Manifest, dict[str, str], list[str]]:
    """The manifest for ``meta`` plus ``recovered`` (field -> source) and ``defaulted`` fields.

    A manifest the file already holds is carried over verbatim: only a ``converted`` section
    is added, and its ``defaulted`` lists the markers that manifest already contained.
    ``from_schema`` is 0 for a pre-1.0 file, whose own ``spectramr_version`` is the converter's.
    """
    held = meta.get("manifest")
    if held is not None:
        _agree(
            "config_fingerprint",
            meta.get("config_fingerprint"),
            held["run"]["config_fingerprint"],
            "manifest.run",
            source,
        )
        manifest = _resolve_stage(dict(held), run_dir)
        recovered, defaulted = {}, _marker_paths(manifest)
    else:
        manifest, recovered, defaulted = _synthesize(
            meta, facts, source=source, version_recorded=from_schema >= 1
        )
    manifest["converted"] = {
        "from_schema": from_schema,
        "tool": CONVERTER_V2,
        "recovered": recovered,
        "defaulted": sorted(set(defaulted)),
    }
    return manifest, recovered, sorted(set(defaulted))  # type: ignore[return-value]


def upgrade_state(
    state: Mapping[str, Any], facts: Mapping[str, Any], *, source: str, run_dir: Path | None = None
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """The schema-2 state for a schema-1 ``state``; every part but ``meta`` is carried as is."""
    meta = state["meta"]
    unknown = sorted(set(meta) - V1_META_KEYS)
    if unknown:
        raise ValueError(f"{source}: unknown meta key(s) {unknown}; nothing was converted")
    manifest, recovered, defaulted = synthesize_manifest(
        meta, facts, source=source, from_schema=1, run_dir=run_dir
    )
    new_meta = {k: v for k, v in meta.items() if k not in ("config_fingerprint", "git_sha")}
    new_meta["schema_version"] = SCHEMA_VERSION
    new_meta["manifest"] = manifest
    return {**state, "meta": new_meta}, recovered, defaulted
