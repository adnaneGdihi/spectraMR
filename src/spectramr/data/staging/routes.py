"""Per-route node-local staging: which files each dataset route reads, and how they are copied.

``ROUTE_STAGING`` is the one owner of that fact. Every route the instantiator can dispatch
has an entry: :class:`Staged` (the route copies the files named by its records or by a
directory root), :class:`NoFiles` (it reads no input files) or :class:`Unstaged` (it reads
files this table does not copy yet; ``data.staging.mode: node_local`` refuses it). A route
with no entry at all is refused under ``node_local`` too, so a new registry name cannot
read the shared filesystem silently.

The copies go through :func:`spectramr.data.staging.folders.stage_sources`, one call per build, so
the train, validation and test halves are staged together and a worker only ever opens
a finished node-local file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.data.staging.background import enqueue
from spectramr.data.staging.copier import unavailable
from spectramr.data.staging.folders import files_of, stage_sources

__all__ = [
    "ROUTE_STAGING",
    "NoFiles",
    "Staged",
    "Unstaged",
    "route_for",
    "stage_records",
    "staging_refusal",
]

#: Record fields that name an input file on the image-domain routes (k-space, NIfTI, mrixfields).
IMAGE_PATH_KEYS: tuple[str, ...] = (
    "primary_path",
    "target_path",
    "mask_path",
    "sampling_mask_path",
    "acceleration_mask_path",
    "kspace_path",
    "image_path",
    "gt_image_path",
    "sensitivity_path",
    "statistics_path",
)


@dataclass(frozen=True)
class Staged:
    """A route that copies the files its records (``keys``) or directory roots name."""

    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class NoFiles:
    """A route whose samples are generated in memory; it reads no input file."""

    reason: str


@dataclass(frozen=True)
class Unstaged:
    """A route that reads files this table does not copy yet; refused under ``node_local``."""

    reason: str


RouteEntry = Staged | NoFiles | Unstaged

ROUTE_STAGING: dict[str, RouteEntry] = {
    "kspace": Staged(IMAGE_PATH_KEYS),
    "m4raw": Staged(("primary_path",)),
    "nifti": Staged(IMAGE_PATH_KEYS),
    "nifti_paired": Staged(IMAGE_PATH_KEYS),
    "dicom": Staged(IMAGE_PATH_KEYS),
    "contrast_aware_paired": Staged(IMAGE_PATH_KEYS),
    "mrixfields": Staged(IMAGE_PATH_KEYS),
    "image_folder": Staged(),
    "npy_slice": Staged(),
    "m4raw_triplet": Staged(),
    "quantitative": Staged(("input_paths", "phase_paths", "map_paths")),
    "cine": Staged(("path", "target_path")),
    "bart_kspace": Staged(),
    "bids_paired": Staged(("input", "target")),
    "png_paired": Staged(("input", "target", "lesion")),
    "field_ref": Staged(("target", "b0_map", "b1_map")),
    "oracle_bssfp": Staged(("stack", "b0_map")),
    "fmri": Staged(("volume",)),
    "synthetic": NoFiles("generates its subjects in memory"),
    "pde_synthetic": NoFiles("generates its problems in memory"),
    "flow_synthetic": NoFiles("generates its phantom in memory"),
    "scanner_twin": NoFiles("simulates its patients and scans in memory"),
    "noncartesian_samples": Staged(
        ("primary_path", "target_path", "sensitivity_path", "trajectory_path", "density_path")
    ),
    # item_paths names the arrays and references of the item's record.
    "solver_items": Staged(("primary_path", "item_paths")),
    # The whole *_image/ tree: its artifact subdirectories are discovered by globbing.
    "preprocessed": Staged(),
    # Staged with its nominal sibling, resolved in place first (see stage_paths).
    "ismrmrd_kspace": Staged(),
}


def has_manifest_roles(config: Any) -> bool:
    """True when ``manifest_roles`` names at least one real manifest path.

    ``ManifestRoleConfigSchema`` always builds empty default role lists, so the block itself is
    always truthy; only a non-empty ``manifest`` entry in inputs, targets or auxiliary means
    there is something to load.
    """
    roles = getattr(config, "manifest_roles", None)
    if not roles:
        return False
    for role in ("inputs", "targets", "auxiliary"):
        for item in getattr(roles, role, []) or []:
            if isinstance(item, dict) and item.get("manifest"):
                return True
    return False


def route_for(data: Any) -> str:
    """The route a ``DataConfig`` dispatches to: the one decision ``create_datasets`` acts on.

    A registered ``dataset_type`` is its own route; the residual ``kspace`` / ``image``
    types resolve through the image-folder condition; ``manifest_roles`` (retired) raises.
    Any other type raises, naming the canonical set.
    """
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
    from spectramr.data.builders.dataset_routes import DATASET_REGISTRY

    DatasetInstantiator._ensure_registered()
    if data.dataset_type in DATASET_REGISTRY:
        return data.dataset_type
    if data.dataset_type not in ("kspace", "image"):
        from spectramr.config.schemas.data import CANONICAL_DATASET_TYPES

        raise ValueError(
            f"dataset_type={data.dataset_type!r} is not recognised. "
            f"Known types: {', '.join(CANONICAL_DATASET_TYPES)}."
        )
    if has_manifest_roles(data):
        raise ValueError(
            "data.manifest_roles names .pkl role manifests, and its route is retired: only "
            "manifest v1 is read (data.source.index_path / paired_manifest_path). Remove "
            "data.manifest_roles."
        )
    if data.dataset_type == "image" and not data.source.index_path:
        return "image_folder"
    return "kspace"


def staging_refusal(data: Any) -> str | None:
    """Why ``data`` cannot be built under ``node_local`` staging, or ``None`` if it can."""
    if data.staging.mode != "node_local":
        return None
    route = route_for(data)
    entry = ROUTE_STAGING.get(route)
    if entry is None:
        return (
            f"data.staging.mode=node_local but dataset route {route!r} has no entry in "
            "spectramr.data.staging.routes.ROUTE_STAGING, so its files would be read from "
            "the shared filesystem. Add an entry, or set data.staging.mode: off."
        )
    if isinstance(entry, Unstaged):
        return (
            f"data.staging.mode=node_local but dataset route {route!r} is not staged: "
            f"{entry.reason}. Set data.staging.mode: off for this arm."
        )
    if (
        isinstance(entry, Staged)
        and data.staging.when == "during"
        and (missing := unavailable()) is not None
    ):
        return f"{missing}. Or set data.staging.when: before."
    return None


def _entry(route: str) -> Staged:
    entry = ROUTE_STAGING.get(route)
    if not isinstance(entry, Staged):
        raise ValueError(
            f"dataset route {route!r} has no staging entry that copies files: {entry!r}"
        )
    return entry


def _leaves(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item)


def _map_paths(value: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_paths(v, fn) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_map_paths(v, fn) for v in value]
    return value


def stage_records(
    cfg: Any,
    route: str,
    *lists: Sequence[dict[str, Any]],
    built: Sequence[bool] | None = None,
) -> list[list[dict]]:
    """``lists`` of records with the route's file fields pointing at the staged copies.

    One staging call covers every list, so train and validation are copied together. A folder of
    DICOM slices is copied file by file into one directory.
    Records are copied, never edited in place. ``cfg.mode == "off"`` returns them unchanged, as
    is a list whose ``built`` flag is false: no dataset will read its files. ``cfg.when ==
    "during"`` queues the copies and keeps the source paths, which the readers redirect.
    """
    keys = _entry(route).keys
    if cfg.mode == "off":
        return [list(records) for records in lists]
    flagged = list(zip(lists, built or [True] * len(lists), strict=True))
    sources = [
        Path(p)
        for records, read in flagged
        if read
        for rec in records
        for k in keys
        if k in rec
        for p in _leaves(rec[k])
    ]
    if cfg.when == "during":
        enqueue(cfg, [f for files in files_of(sources).values() for f in files])
        return [list(records) for records in lists]
    mapping = stage_sources(cfg, sources)

    def staged(path: str) -> str:
        return str(mapping[Path(path)])

    def repointed(rec: dict[str, Any]) -> dict[str, Any]:
        return {**rec, **{k: _map_paths(rec[k], staged) for k in keys if k in rec}}

    return [[repointed(r) for r in records] if read else list(records) for records, read in flagged]
