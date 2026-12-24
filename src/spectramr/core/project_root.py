"""The checkout root that manifest and data paths resolve against (``data.index.path_resolver``).

The nearest ancestor of this file holding ``pyproject.toml`` (the working directory if none
does). ``path_resolver`` tries ``PROJECT_ROOT`` before this walk and ``SPECTRAMR_DATA_ROOT``
after it.

It is not the only resolver: ``PathNormalizer.get_project_root`` (config path fields) reads
``SPECTRAMR_ROOT`` and falls back to the working directory, and ``tools.cluster_explorer``
walks up to ``.git``/``pyproject.toml`` with no environment override.
"""

from pathlib import Path


def find_project_root() -> Path:
    """Walk up from this file to the directory containing ``pyproject.toml``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()
