"""Scanner for imports of the doomed data-layer set from surviving ``src/`` and ``scripts/`` code.

Not a test module. The gate is ``test_doomed_import_closure.py``; the plants are
``tests/unit/architecture/test_doomed_import_closure_plants.py``.
"""

from __future__ import annotations

import ast
import collections
from pathlib import Path

from ._fitness_lib import REPO_ROOT, SRC_ROOT, parse_file, src_files
from .test_layer_direction import (
    _dynamic_import,
    _importer_aliases,
    _module_index,
    _package_of,
    _resolve_relative,
)

#: What the torchio-API removal deletes: the owner packages, the two torchio builders beside the
#: surviving ones, and ``data.backend``, which is how ``tio`` is reached.
DOOMED: tuple[str, ...] = (
    "spectramr.data.volumes",
    "spectramr.data.transforms",
    "spectramr.data.datasets",
    "spectramr.data.patches",
    "spectramr.data.backend",
    "spectramr.data.builders.torchio_queue_builder",
    "spectramr.data.builders.torchio_subject_builder",
)


def _under(name: str, pkg: str) -> bool:
    return name == pkg or name.startswith(pkg + ".")


def is_doomed(name: str) -> bool:
    return any(_under(name, d) for d in DOOMED)


def _reached(
    node: ast.AST, package: str | None, modules: frozenset[str], aliases: dict
) -> list[str]:
    """The module(s) one import statement or literal ``import_module`` call names, most specific."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom):
        base = (
            _resolve_relative(node.module or "", node.level, package)
            if node.level and package
            else node.module
        )
        if not base:
            return []
        subs = [f"{base}.{a.name}" for a in node.names if f"{base}.{a.name}" in modules]
        return subs + ([base] if len(subs) < len(node.names) else [])
    if isinstance(node, ast.Call):
        target = _dynamic_import(node, package, aliases)
        return [target] if target else []
    return []


def scan_file(tree: ast.AST, package: str | None, modules: frozenset[str]) -> collections.Counter:
    """``doomed module -> number of import statements`` reaching it, function-local included."""
    nodes = list(ast.walk(tree))
    aliases = _importer_aliases(nodes)
    found: collections.Counter = collections.Counter()
    for node in nodes:
        for name in _reached(node, package, modules, aliases):
            if is_doomed(name):
                found[name] += 1
    return found


def _is_doomed_file(mod: str) -> bool:
    return is_doomed(mod)


def scan(src_root: Path = SRC_ROOT, scripts_root: Path | None = None) -> set[str]:
    """Baseline entries ``<file> -> <module> (<n> imports)`` for every surviving importer."""
    scripts_root = REPO_ROOT / "scripts" if scripts_root is None else scripts_root
    files = src_files(src_root)
    modules = _module_index(files, src_root)
    out: set[str] = set()
    trees: list[tuple[Path, Path, str | None]] = [
        (p, p.relative_to(src_root.parent), _package_of(p, src_root)) for p in files
    ]
    trees += [(p, p.relative_to(scripts_root.parent), None) for p in src_files(scripts_root)]
    for path, rel, package in trees:
        mod = rel.with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__")
        if _is_doomed_file(mod):
            continue
        try:
            tree = parse_file(path)
        except SyntaxError as exc:
            raise AssertionError(f"{rel} does not parse, so it cannot be checked: {exc}") from exc
        for name, count in scan_file(tree, package, modules).items():
            root = "src/" if rel.parts[0] == "spectramr" else ""
            out.add(f"{root}{rel.as_posix()} -> {name} ({count} imports)")
    return out
