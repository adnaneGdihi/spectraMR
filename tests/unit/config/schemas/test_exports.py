"""The lazy export table of ``spectramr.config.schemas`` agrees with ``__all__`` and resolves."""

from __future__ import annotations

import importlib

import spectramr.config.schemas as schemas
from spectramr.config.schemas._exports import _EXPORTS


def test_the_export_table_matches_all() -> None:
    assert sorted(schemas.__all__) == sorted(_EXPORTS)


def test_every_export_resolves_to_its_defining_module() -> None:
    for name, module in _EXPORTS.items():
        owner = importlib.import_module(f"spectramr.config.schemas.{module}")
        assert getattr(schemas, name) is getattr(owner, name)
