"""The source trees whose code counts as a reader of a config key.

One definition for both key scanners: the ripgrep consumer index
(``tools/audit/schema_key_consumption.py``) and the call-graph analysis
(:mod:`spectramr.config.key_reachability_index`). A key read by a first-party
plugin shipped in this repository (``plugins/<name>/src/``) is read: its
strategies run under ``spectramr train`` like the package's own. ``tests/``,
``experiments/`` and a plugin's own tests are never readers, and the package's
``config/schemas/`` is a declaration, not a read.
"""

from __future__ import annotations

from pathlib import Path

#: The checkout this module sits in (``src/spectramr/config/`` -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[3]

#: Relative to the repo root: the package and the zone inside it that only declares keys.
PACKAGE_REL = Path("src") / "spectramr"
SCHEMA_REL = PACKAGE_REL / "config" / "schemas"

#: Modules that only copy declared-but-unapplied knobs into provenance; a stamp is not an application.
STAMP_ONLY_MODULES = frozenset({PACKAGE_REL / "data" / "builders" / "unread_knobs.py"})


def reader_source_roots(
    repo_root: Path = REPO_ROOT, *, include_plugins: bool = True
) -> tuple[Path, ...]:
    """The package, then each first-party plugin's ``src/`` tree, in a stable order.

    ``include_plugins=False`` gives the package alone, the scope before plugins counted.
    """
    roots = [repo_root / PACKAGE_REL]
    if include_plugins:
        roots.extend(sorted(p for p in (repo_root / "plugins").glob("*/src") if p.is_dir()))
    return tuple(roots)


def is_declaration(path: Path, repo_root: Path = REPO_ROOT) -> bool:
    """Whether ``path`` sits in the package's schema zone, where naming a key declares it."""
    return (repo_root / SCHEMA_REL) in path.parents


def is_stamp_only(path: Path, repo_root: Path = REPO_ROOT) -> bool:
    """Whether ``path`` is a :data:`STAMP_ONLY_MODULES` module, whose reads do not consume a key."""
    return any(repo_root / rel == path for rel in STAMP_ONLY_MODULES)


__all__ = [
    "PACKAGE_REL",
    "REPO_ROOT",
    "SCHEMA_REL",
    "STAMP_ONLY_MODULES",
    "is_declaration",
    "is_stamp_only",
    "reader_source_roots",
]
