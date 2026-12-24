"""Centralized path resolution for cross-environment portability.

Resolves data paths between local development and cluster environments
using a single rule: relative paths are joined with the auto-detected
project root; absolute paths are used as-is.

The primary root is ``PROJECT_ROOT`` if set, else the ``pyproject.toml`` found by
walking up from this file. A relative path is tried against it first, then against
``SPECTRAMR_DATA_ROOT`` (if set), and the first existing candidate wins.

On a cluster, set ``PROJECT_ROOT`` to the repository and ``SPECTRAMR_DATA_ROOT`` to
the data directory. Locally, auto-detection finds the repo root automatically.
"""

import os
from pathlib import Path

from spectramr.core.project_root import find_project_root


def _resolution_roots() -> list[Path]:
    """Absolute roots a relative path is tried against, in order, without duplicates.

    The repository root (``PROJECT_ROOT``, else the ``pyproject.toml`` walk) comes first,
    because YAMLs and manifests write ``databases/...`` relative to it; then
    ``SPECTRAMR_DATA_ROOT``, which ``.env`` points at the data directory itself.
    """
    roots = [Path(os.environ.get("PROJECT_ROOT") or find_project_root())]
    data_root = os.environ.get("SPECTRAMR_DATA_ROOT")
    if data_root:
        roots.append(Path(data_root))
    unique: list[Path] = []
    for root in (r.resolve() for r in roots):
        if root not in unique:
            unique.append(root)
    return unique


# Known absolute prefixes from legacy configs that should be stripped.
# Extend via the SPECTRAMR_LEGACY_ABS_PREFIXES env var (colon-separated) if you
# have your own cluster mount roots to handle.
_LEGACY_ABS_PREFIXES = [
    p for p in os.environ.get("SPECTRAMR_LEGACY_ABS_PREFIXES", "").split(":") if p
]


class PathResolver:
    """Centralized service for resolving paths between local and cluster environments.

    Relative paths resolve only against the project root, never the process CWD,
    so the same manifest or YAML names the same file from any start directory.
    """

    @staticmethod
    def resolve(path: str, *, must_exist: bool = True) -> str:
        """Resolve a data path to a concrete path on this machine.

        Args:
            path: A relative or absolute path string from a manifest or YAML config.
            must_exist: When True (default) raise if no candidate exists. Callers
                that name a write destination must pass ``must_exist=False``.

        Returns:
            The first existing candidate, or (with ``must_exist=False``) the primary
            candidate when none exists.

        Raises:
            FileNotFoundError: ``must_exist`` is True and no candidate exists. The
                message lists every candidate tried.

        Candidates, in order:
            1. Relative path: ``<project_root>/<path>``.
            2. Absolute path: the path itself, then, for each legacy prefix in
               ``SPECTRAMR_LEGACY_ABS_PREFIXES``, the prefix-stripped path joined to
               the project root.
        """
        if not path:
            return path

        p = Path(path)
        roots = _resolution_roots()
        project_root = roots[0]

        if not p.is_absolute():
            candidates = [root / p for root in roots]
        else:
            candidates = [p]
            path_str = str(p)
            for prefix in _LEGACY_ABS_PREFIXES:
                if path_str.startswith(prefix):
                    candidates.append(project_root / path_str[len(prefix) :].lstrip("/"))

        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve()) if candidate == p else str(candidate)

        if not must_exist:
            return str(candidates[0])
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Cannot resolve {path!r}: no candidate exists. Tried: {tried}")
