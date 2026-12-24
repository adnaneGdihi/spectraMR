"""Which records a manifest route reads: the declared manifest v1, or a directory to scan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.data.index.manifest_v1 import REGENERATE, ManifestRefusedError, V1Index, load_v1
from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.splits.declared_subjects import naming_for

__all__ = ["ManifestSource", "manifest_source"]


@dataclass(frozen=True)
class ManifestSource:
    """A route's records (a manifest, or a directory and its crate profile) and its naming rule."""

    path: str
    knob: str
    naming: str
    profile: str | None = None

    def read(
        self, strategy: dict[str, Any], seed: int, select: dict[str, Any] | None = None
    ) -> V1Index:
        return load_v1(
            self.path,
            knob=self.knob,
            strategy=strategy,
            seed=seed,
            naming=self.naming,
            select=select,
            profile=self.profile,
        )


def manifest_source(data: Any, attr: str) -> ManifestSource:
    """The manifest ``data.source.<attr>`` names, else the one ``data.datasets`` directory.

    A directory is scanned by the crate profile its ``name`` names; the crate refuses an unknown
    profile with the legal ones.

    Raises:
        ManifestRefusedError: neither a manifest nor exactly one scannable directory is declared.
    """
    knob = f"data.source.{attr}"
    naming = naming_for(data.dataset_type)
    if value := getattr(data.source, attr):
        return ManifestSource(str(value), knob, naming)
    dirs = [d for d in (getattr(data, "datasets", None) or []) if d.path]
    if len(dirs) != 1 or dirs[0].split == "val":
        named = [f"{d.name}:{d.split}" for d in dirs]
        raise ManifestRefusedError(
            f"dataset_type={data.dataset_type!r} declares no {knob} and {len(dirs)} scannable "
            f"data.datasets entries {named}. Name a manifest v1 in {knob} (write it with "
            f"{REGENERATE}), or one data.datasets entry (split train or both) whose name is a "
            "spectramr_io manifest profile, for the crate to scan."
        )
    ds = dirs[0]
    root = PathResolver.resolve(ds.path, must_exist=False)
    return ManifestSource(root, f"data.datasets[{ds.name!r}].path", naming, profile=ds.name)
