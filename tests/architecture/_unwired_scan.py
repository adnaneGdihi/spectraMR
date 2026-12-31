"""AST census of code that exists but that no production path names (non-negotiable 16).

Name-based, so it under-reports: a symbol sharing its name with a live one, or named only
by a caller that is itself dead, counts as reached. Not a test module -- ``test_unwired_symbols.py`` owns the assertions.
"""

from __future__ import annotations

import ast
import functools
import re
from collections import defaultdict
from pathlib import Path

from ._fitness_lib import REPO_ROOT, _decorator_names, parse_file, src_files

#: Trees whose references count as production use. ``tests/`` is deliberately absent:
#: a symbol only its own test calls is the shape this gate exists to catch.
PRODUCTION_TREES = ("src", "scripts", "tools")
_IDENTIFIER = re.compile(r"^[A-Za-z_][\w.:]*$")
_DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _is_registered(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """A ``register*`` decorator hands the object to a registry, which is its caller."""
    return any(name.lstrip("_").startswith("register") for name in _decorator_names(node))


def _names(node: ast.AST, is_init: bool, skip: set[int]):
    """Every name ``node`` uses. ``__init__`` re-exports and ``__all__`` are not uses."""
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Attribute):
        yield node.attr
    elif isinstance(node, ast.ImportFrom) and not is_init:
        yield from (a.name for a in node.names)
    elif isinstance(node, ast.Constant) and id(node) not in skip:
        value = node.value
        if isinstance(value, str) and len(value) < 200 and _IDENTIFIER.match(value):
            yield from re.split(r"[.:]", value)


def _is_all_assignment(node: ast.AST) -> bool:
    targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
    return any(getattr(t, "id", None) == "__all__" for t in targets)


def unreferenced_symbols(root: Path) -> set[str]:
    """``file::name`` for each top-level class or function nothing else names."""
    refs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    defined: list[tuple[str, str]] = []
    for tree_name in PRODUCTION_TREES:
        for path in src_files(root / tree_name):
            rel = path.relative_to(root).as_posix()
            skip: set[int] = set()  # docstrings; ``ast.walk`` yields an ``Expr`` before its child
            is_init = path.name == "__init__.py"
            for top in parse_file(path).body:
                if isinstance(top, ast.Assign | ast.AugAssign | ast.AnnAssign) and (
                    _is_all_assignment(top)
                ):
                    continue
                owner = top.name if isinstance(top, _DEFS) else ""
                if isinstance(top, _DEFS) and tree_name == "src" and not _is_registered(top):
                    defined.append((rel, owner))
                for node in ast.walk(top):
                    if isinstance(node, ast.Expr):
                        skip.add(id(node.value))
                    for name in _names(node, is_init, skip):
                        refs[name].add((rel, owner))
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        for word in re.findall(r"[A-Za-z_]\w+", pyproject.read_text(encoding="utf-8")):
            refs[word].add(("pyproject.toml", ""))
    return {
        f"{rel}::{name}"
        for rel, name in defined
        if not name.startswith("__") and not refs.get(name, set()) - {(rel, name)}
    }


@functools.lru_cache(maxsize=1)
def repo_unreferenced_symbols() -> frozenset[str]:
    """The census of this repository, taken once per process (~30 s uncached)."""
    return frozenset(unreferenced_symbols(REPO_ROOT))
