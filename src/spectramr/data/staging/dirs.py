"""Directory-level staging for the routes in :mod:`spectramr.data.staging.routes`.

Stems, bare paths, directory roots and manifest samples: every shape that is copied as
one side-by-side tree (or one ``stage_files`` call) rather than record by record.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from spectramr.data.staging import stage_files, stage_tree
from spectramr.data.staging.background import stays_before
from spectramr.data.staging.routes import _entry

__all__ = ["stage_manifest_samples", "stage_paths", "stage_roots", "stage_stems"]

_GB = 1e9


def _stage_dir_set(cfg: Any, route: str, root: Path, rels: Sequence[str]) -> str:
    """One directory's members, staged side by side as one tree; the copy's directory.

    Files that a reader resolves relative to one another (a BART header and its data, a
    nominal sibling, a tree read by relative path) must share one versioned directory, so
    they go through ``stage_tree``. ``max_tree_gb`` caps the bytes one such tree may copy.
    """
    total = sum((root / r).stat().st_size for r in rels)
    if total / _GB > cfg.max_tree_gb:
        raise ValueError(
            f"data.staging: {root} would copy {total / _GB:.1f} GB, over "
            f"data.staging.max_tree_gb={cfg.max_tree_gb:g}. Raise the cap or stage fewer files."
        )
    stays_before(cfg, route, f"the tree under {root}")
    return stage_tree(cfg, root, rels)


def stage_stems(cfg: Any, route: str, *lists: Sequence[str]) -> list[list[str]]:
    """BART-style stems: each stem names a ``<stem>.cfl`` / ``<stem>.hdr`` pair, copied side by side."""
    _entry(route)
    if cfg.mode == "off":
        return [list(stems) for stems in lists]
    members: dict[Path, set[str]] = {}
    for stems in lists:
        for stem in stems:
            members.setdefault(Path(stem).parent, set()).update(
                f"{Path(stem).name}{ext}" for ext in (".cfl", ".hdr")
            )
    staged = {d: _stage_dir_set(cfg, route, d, sorted(names)) for d, names in members.items()}
    return [[str(Path(staged[Path(s).parent]) / Path(s).name) for s in stems] for stems in lists]


def stage_roots(
    cfg: Any, route: str, roots: Sequence[str | Path], names: Sequence[str] | None = None
) -> list[str]:
    """The directories to read ``roots`` from: each one, or its node-local copy as one tree.

    ``names`` restricts the copy to those direct children of each root (a name absent from
    a root stays absent in the copy). Without ``names`` the whole tree under each root is copied.
    """
    _entry(route)
    paths = [Path(r) for r in roots]
    if cfg.mode == "off":
        return [str(p) for p in paths]
    out: list[str] = []
    for root in paths:
        if names is None:
            rels = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        else:
            rels = sorted(n for n in set(names) if (root / n).is_file())
        out.append(_stage_dir_set(cfg, route, root, rels) if rels else str(root))
    return out


def stage_paths(
    cfg: Any,
    route: str,
    *lists: Sequence[str],
    companion: Callable[[str], Sequence[str]] | None = None,
) -> list[list[str]]:
    """Bare path strings with each one, and its companions, copied; the strings become the copies.

    ``companion`` names files a read of a path also needs (the ISMRMRD nominal sibling). It is
    called in the main process, so a companion that is ambiguous or absent raises here, as it
    would in place, and it must sit beside its path. Mode ``off`` calls neither.
    """
    _entry(route)
    if cfg.mode == "off":
        return [list(paths) for paths in lists]
    members: dict[Path, set[str]] = {}
    for paths in lists:
        for p in paths:
            here = Path(p)
            members.setdefault(here.parent, set()).add(here.name)
            for c in companion(p) if companion is not None else ():
                there = Path(c)
                if there.parent != here.parent:
                    raise ValueError(f"data.staging: companion {c} of {p} is not beside it")
                members[there.parent].add(there.name)
    staged = {d: _stage_dir_set(cfg, route, d, sorted(names)) for d, names in members.items()}
    return [[str(Path(staged[Path(p).parent]) / Path(p).name) for p in paths] for paths in lists]


def stage_manifest_samples(
    cfg: Any,
    route: str,
    grouped: dict[str, dict[str, dict[str, Any]]],
    *,
    resolve: Callable[[str], str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Manifest samples (``{file_id: {role: sample}}``) with their file fields pointing at copies.

    ``resolve`` is the caller's path resolution (``PathResolver.resolve``), applied before the
    copy so the staged path is the one the caller would have read. Mode ``off`` returns the
    samples unchanged.
    """
    _entry(route)
    if cfg.mode == "off":
        return grouped
    keys = ("path", "coil_sensitivity_path")
    sources = [
        Path(resolve(sample[k]))
        for samples in grouped.values()
        for sample in samples.values()
        for k in keys
        if sample.get(k)
    ]
    stays_before(cfg, route, "its manifest samples")
    mapping, _ = stage_files(sources, cfg)
    return {
        file_id: {
            role: {
                **sample,
                **{k: str(mapping[Path(resolve(sample[k]))]) for k in keys if sample.get(k)},
            }
            for role, sample in samples.items()
        }
        for file_id, samples in grouped.items()
    }
