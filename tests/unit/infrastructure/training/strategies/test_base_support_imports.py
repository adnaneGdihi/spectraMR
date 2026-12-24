"""``strategies/base_support`` keeps its imports absolute and never imports ``strategies.base`` at module level.

A relative import moved verbatim out of ``base.py`` resolves one package deeper and fails
only when that code runs; a module-level ``base`` import is a cycle with the class that
binds these modules in its body.
"""

from __future__ import annotations

import ast
from pathlib import Path

import spectramr.infrastructure.training.strategies.base_support as support

BASE = "spectramr.infrastructure.training.strategies.base"


def violations(source: str) -> list[str]:
    tree = ast.parse(source)
    found = [
        f"relative import line {n.lineno}"
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.level
    ]
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == BASE:
            found.append(f"module-level base import line {n.lineno}")
        if isinstance(n, ast.Import) and any(a.name == BASE for a in n.names):
            found.append(f"module-level base import line {n.lineno}")
    return found


def test_no_support_module_imports_relatively_or_cyclically() -> None:
    files = sorted(Path(support.__file__).parent.glob("*.py"))
    assert len(files) > 1
    assert {f: violations(f.read_text()) for f in files if violations(f.read_text())} == {}


def test_the_detector_sees_a_relative_and_a_cyclic_import() -> None:
    assert violations("from ..utils import x\n")
    assert violations(f"from {BASE} import BaseTrainingStrategy\n")
    assert not violations(f"def f():\n    from {BASE} import BaseTrainingStrategy\n")
