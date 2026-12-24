"""Nothing under ``src/`` or ``scripts/`` imports torchkbnufft; only the tests' oracle does.

An importer is a second NUFFT owner that ``data.nufft_backend`` does not reach, so the gate scans
every module for each way Python can import it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "torchkbnufft"
_DYNAMIC = {"import_module", "__import__", "find_spec"}


def _top(name: str | None) -> str:
    return (name or "").split(".")[0]


def imports_of_package(source: str) -> list[int]:
    """Line numbers that import ``torchkbnufft``, statically or through importlib."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Import) and any(_top(a.name) == PACKAGE for a in node.names)) or (
            isinstance(node, ast.ImportFrom) and node.level == 0 and _top(node.module) == PACKAGE
        ):
            lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            first = node.args[0] if node.args else None
            if (
                name in _DYNAMIC
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and _top(first.value) == PACKAGE
            ):
                lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "source",
    [
        "import torchkbnufft",
        "import torchkbnufft as tkbn",
        "import os, torchkbnufft.modules",
        "from torchkbnufft import KbNufft",
        "from torchkbnufft.modules import KbNufft as K",
        "def f():\n    import torchkbnufft\n    return torchkbnufft",
        "try:\n    import torchkbnufft\nexcept ImportError:\n    pass",
        "import importlib\nm = importlib.import_module('torchkbnufft')",
        "from importlib import import_module\nm = import_module('torchkbnufft.modules')",
        "m = __import__('torchkbnufft')",
        "import importlib.util\nok = importlib.util.find_spec('torchkbnufft')",
    ],
)
def test_every_import_shape_is_caught(source: str) -> None:
    assert imports_of_package(source), source


@pytest.mark.parametrize(
    "source",
    [
        '"""Delegates to torchkbnufft."""',
        "backend = 'torchkbnufft'",
        "from spectramr.infrastructure.physics.nufft import dispatch",
        "import torchkbnufft_compat",
        "from .torchkbnufft import x",
    ],
)
def test_naming_the_backend_is_not_an_import(source: str) -> None:
    assert imports_of_package(source) == []


def runtime_importers(root: Path) -> dict[str, list[int]]:
    """Every module under ``root/src`` and ``root/scripts`` that imports torchkbnufft, by line."""
    found = {}
    for top in ("src", "scripts"):
        for path in sorted((root / top).rglob("*.py")):
            lines = imports_of_package(path.read_text(encoding="utf-8"))
            if lines:
                found[path.relative_to(root).as_posix()] = lines
    return found


@pytest.mark.parametrize(
    "source",
    [
        "import torchkbnufft\n",
        "from torchkbnufft import KbNufft\n",
        "def f():\n    import torchkbnufft\n    return torchkbnufft\n",
    ],
)
@pytest.mark.parametrize("top", ["src/spectramr/infrastructure/physics", "scripts/tools"])
def test_a_planted_importer_turns_the_scan_red(tmp_path: Path, top: str, source: str) -> None:
    planted = tmp_path / top / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(source, encoding="utf-8")
    (tmp_path / top / "clean.py").write_text("backend = 'torchkbnufft'\n", encoding="utf-8")
    assert list(runtime_importers(tmp_path)) == [f"{top}/planted.py"]


def test_no_runtime_module_imports_torchkbnufft() -> None:
    found = runtime_importers(ROOT)
    assert not found, f"torchkbnufft is imported by a runtime module: {found}"
