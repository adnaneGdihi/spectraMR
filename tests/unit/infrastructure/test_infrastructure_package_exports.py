"""``spectramr.infrastructure`` exports only names that exist."""

from __future__ import annotations

import importlib


def test_every_exported_name_exists() -> None:
    """A dangling `__all__` entry makes `from spectramr.infrastructure import *` raise."""
    module = importlib.import_module("spectramr.infrastructure")
    assert [n for n in module.__all__ if not hasattr(module, n)] == []
