"""Unit tests for ``spectramr.core.project_root``."""

from __future__ import annotations

import pytest

from spectramr.core.project_root import find_project_root

pytestmark = pytest.mark.unit


def test_the_walk_finds_the_checkout_holding_pyproject() -> None:
    assert (find_project_root() / "pyproject.toml").exists()
