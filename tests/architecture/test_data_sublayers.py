"""P1 of RULING.md (2026-12-07) section 8.1: the Python data package's transform sublayer edge.

A transform (L5, ``data/plane/project``) imports no dataset and no builder, which forbids the
datasets/transforms import cycle (V46, V47). Existing edges are baselined in
``baselines/data_sublayers.txt``, existing debt to shrink only.

The ruling's other two P1 clauses already have owners and are not checked here (non-negotiable
17): ``data/`` importing ``infrastructure`` outside ``infrastructure.physics`` is
``test_layer_direction.py`` (``LAYER_EXEMPT``), and a file opened inside ``data/`` outside
``readers/`` is ``test_data_io_funnel.py``.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

from ._fitness_lib import BASELINE_DIR, load_baseline, parse_file, src_files
from .test_layer_direction import (
    _DYNAMIC_IMPORTERS,
    _collect_imports,
    _importer_aliases,
    _module_index,
    _package_of,
)

pytestmark = pytest.mark.architecture

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "spectramr"
BASELINE = "data_sublayers.txt"

#: Member package -> the packages it may not import.
FORBIDDEN: dict[str, tuple[str, ...]] = {
    "spectramr.data.plane.project": ("spectramr.data.plane.datasets", "spectramr.data.builders"),
}


def _under(name: str, pkg: str) -> bool:
    return name == pkg or name.startswith(pkg + ".")


def _dynamic_unresolved(tree: ast.AST) -> int:
    """``import_module``/``__import__`` calls whose target is not a literal: undecidable."""
    nodes = list(ast.walk(tree))
    aliases = _importer_aliases(nodes)
    count = 0
    for node in nodes:
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        local = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if aliases.get(local) in _DYNAMIC_IMPORTERS and not (
            isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
        ):
            count += 1
    return count


def scan(src_root: Path = SRC_ROOT) -> set[str]:
    """``<file> -> <module>`` per forbidden import, and ``-> dynamic import`` where undecidable."""
    files = src_files(src_root)
    modules = _module_index(files, src_root)
    out: set[str] = set()
    for path in files:
        mod = str(path.relative_to(src_root.parent).with_suffix("")).replace("/", ".")
        member = next((m for m in FORBIDDEN if _under(mod, m)), None)
        if member is None:
            continue
        rel = path.relative_to(src_root.parent).as_posix()
        try:
            tree = parse_file(path)
        except SyntaxError as exc:
            raise AssertionError(f"{rel} does not parse, so it cannot be checked: {exc}") from exc
        found = {
            imp
            for imp in _collect_imports(
                tree, package=_package_of(path, src_root), modules=modules
            )
            if any(_under(imp, f) for f in FORBIDDEN[member])
        }
        # ``from pkg import sub`` yields both ``pkg`` and ``pkg.sub``; keep the most specific.
        out |= {f"{rel} -> {i}" for i in found if not any(o.startswith(i + ".") for o in found)}
        if _dynamic_unresolved(tree):
            out.add(f"{rel} -> dynamic import")
    return out


@functools.cache
def _real() -> frozenset[str]:
    return frozenset(scan())


def test_no_new_datasets_transforms_edges() -> None:
    """A transform imports no dataset or builder; a dataset imports no transform or builder."""
    new = sorted(_real() - load_baseline(BASELINE))
    assert not new, (
        "New edge(s) between data/datasets and data/plane/project (or into data/builders); move the "
        "shared code below both, never add the edge to the baseline:\n  " + "\n  ".join(new)
    )


def test_data_sublayers_baseline_has_no_stale_entries() -> None:
    """An entry whose import is gone must leave the baseline in the same change."""
    stale = sorted(load_baseline(BASELINE) - _real())
    assert not stale, (
        f"Stale entries in {BASELINE_DIR.name}/{BASELINE} (the edge is gone; delete the line):\n  "
        + "\n  ".join(stale)
    )
