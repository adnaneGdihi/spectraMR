"""Every name a ``spectramr.models`` package lists in ``__all__`` can be read from it."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.architecture

SRC = Path(__file__).resolve().parents[2] / "src"
PACKAGES = sorted(
    ".".join(init.parent.relative_to(SRC).parts)
    for init in (SRC / "spectramr" / "models").rglob("__init__.py")
)


def unresolved_exports(package: str) -> list[str]:
    module = importlib.import_module(package)
    return [name for name in getattr(module, "__all__", ()) if not hasattr(module, name)]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_export_resolves(package: str) -> None:
    assert unresolved_exports(package) == []


def test_planted_export_without_a_definition_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "planted_exports.py").write_text('__all__ = ["kept", "gone"]\nkept = 1\n')
    monkeypatch.syspath_prepend(tmp_path)
    try:
        assert unresolved_exports("planted_exports") == ["gone"]
    finally:
        sys.modules.pop("planted_exports", None)
