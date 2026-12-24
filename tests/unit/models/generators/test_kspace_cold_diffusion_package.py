"""The ``kspace_cold_diffusion`` package keeps absolute imports and small files."""

from __future__ import annotations

import ast
from pathlib import Path

import spectramr.models.generators.kspace_cold_diffusion as package

ROOT = Path(package.__file__).parent
FILES = sorted(ROOT.rglob("*.py"))


def _relative_imports(path: Path) -> list[int]:
    tree = ast.parse(path.read_text())
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level > 0]


def test_the_package_is_not_empty() -> None:
    assert len(FILES) > 10


def test_no_module_uses_a_relative_import() -> None:
    """A relative import inside a moved body resolves against the new package, only when run."""
    found = {str(p.relative_to(ROOT)): _relative_imports(p) for p in FILES}
    assert {k: v for k, v in found.items() if v} == {}


def test_the_relative_import_scan_can_fail(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text("def f():\n    from .x import y\n")
    assert _relative_imports(planted) == [2]


#: The class shell keeps the public ``__init__`` signature and docstring and the class
#: attributes' rationale; its ceiling is the baseline entry in ``large_files.txt``.
_SHELL = {"generator.py": 435}


def test_every_module_is_under_300_lines() -> None:
    long = {str(p.relative_to(ROOT)): len(p.read_text().splitlines()) for p in FILES}
    allowed = {k: v for k, v in long.items() if v > _SHELL.get(k, 300)}
    assert allowed == {}
