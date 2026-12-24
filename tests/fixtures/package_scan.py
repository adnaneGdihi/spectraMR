"""Source scans that must read every file of a module that may later become a package.

``inspect.getsource(package)`` returns only ``__init__.py``, so a scan written against a
single module goes vacuous the day it is split. These helpers take a path and cover both.
"""

from __future__ import annotations

import ast
from pathlib import Path


def package_sources(path: Path) -> list[Path]:
    """The ``.py`` files of ``path``: all of a package directory, or the one module file."""
    if path.is_dir():
        return sorted(path.rglob("*.py"))
    return [path.with_suffix(".py")]


def _writes_environ(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        targets: list[ast.AST] = []
        if isinstance(sub, ast.Assign):
            targets = list(sub.targets)
        elif isinstance(sub, ast.AugAssign):
            targets = [sub.target]
        for tgt in targets:
            if (
                isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Attribute)
                and tgt.value.attr == "environ"
            ):
                return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Attribute)
            and sub.func.value.attr == "environ"
            and sub.func.attr in {"setdefault", "update", "pop", "clear"}
        ):
            return True
    return False


def module_level_environ_writes(path: Path) -> list[str]:
    """``file: stmt`` for each import-time ``os.environ`` write in any file under ``path``."""
    found = []
    for f in package_sources(path):
        for stmt in ast.parse(f.read_text(encoding="utf-8")).body:
            if not isinstance(
                stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
            ) and _writes_environ(stmt):
                found.append(f"{f.name}: {ast.dump(stmt)[:120]}")
    return found


def torchvision_try_owners(path: Path) -> list[tuple[Path, ast.Try]]:
    """Each (file, top-level ``try``) under ``path`` whose body imports ``torchvision``."""
    owners = []
    for f in package_sources(path):
        for node in ast.parse(f.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Try) and any(
                isinstance(n, ast.Import) and n.names[0].name == "torchvision" for n in node.body
            ):
                owners.append((f, node))
    return owners
