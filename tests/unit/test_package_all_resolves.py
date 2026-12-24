"""Every name a package lists in ``__all__`` is bound on the package.

These packages re-export (and, for generators, register) through their
``__init__``. Listing a name that is not bound breaks ``from pkg import *``
and no linter reports it.
"""

from __future__ import annotations

import importlib

import pytest

PACKAGES = [
    "spectramr.config.schemas.training",
    "spectramr.data.plane.project",
    "spectramr.infrastructure.training.strategies",
    "spectramr.models.diffusion",
    "spectramr.models.generators",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_all_name_is_bound(package: str) -> None:
    module = importlib.import_module(package)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert not missing, f"{package}.__all__ lists unbound names: {missing}"
