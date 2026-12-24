"""A strategy whose loss reads ``batch["target"]`` declares ``reads_raw_batch_target``.

``adapters.pre_loss_target`` is applied to ``target_batch`` only, so the adapter builder
refuses the chain on a declaring class. The scan follows ``self`` methods and functions of
the same module from ``_compute_losses_impl``; a helper imported from elsewhere is not seen.
A loss that also reads ``target_batch`` is taken to prefer it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._fitness_lib import _helper_closure, parse_file, qualified_functions, src_files

STRATEGIES = (
    Path(__file__).resolve().parents[2] / "src/spectramr/infrastructure/training/strategies"
)
RAW_BATCH_NAMES = {"batch", "batch_data", "batch_dict", "raw_batch"}


def _name(node: ast.AST) -> str:
    return getattr(node, "id", getattr(node, "attr", ""))


def _is_target(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "target"


def _is_raw_read(node: ast.AST) -> bool:
    """``batch["target"]``, ``batch.get("target")`` or ``read_batch_field(batch, "target")``."""
    if isinstance(node, ast.Subscript):
        loads = isinstance(node.ctx, ast.Load) and _name(node.value) in RAW_BATCH_NAMES
        return loads and _is_target(node.slice)
    if not isinstance(node, ast.Call):
        return False
    called = node.func
    if _name(called) == "read_batch_field":
        return len(node.args) > 1 and _is_target(node.args[1])
    getter = isinstance(called, ast.Attribute) and called.attr == "get"
    return getter and _name(called.value) in RAW_BATCH_NAMES and any(map(_is_target, node.args[:1]))


def _declares(cls: ast.ClassDef) -> bool:
    return any(
        isinstance(stmt, ast.Assign)
        and any(_name(t) == "reads_raw_batch_target" for t in stmt.targets)
        and getattr(stmt.value, "value", None) is True
        for stmt in cls.body
    )


def scan(tree: ast.Module) -> tuple[set[str], set[str]]:
    """``(classes whose loss reads the raw target, classes declaring that it does)``."""
    functions = qualified_functions(tree)
    readers: set[str] = set()
    declaring: set[str] = set()
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if _declares(cls):
            declaring.add(cls.name)
        root = f"{cls.name}._compute_losses_impl"
        reached = _helper_closure(functions, [root], frozenset())
        nodes = [node for name in reached for node in ast.walk(functions[name])]
        prefers_prepared = any(
            isinstance(n, ast.Name) and n.id == "target_batch" and isinstance(n.ctx, ast.Load)
            for n in nodes
        )
        if not prefers_prepared and any(map(_is_raw_read, nodes)):
            readers.add(cls.name)
    return readers, declaring


def test_every_raw_target_reader_declares_it_and_no_declaration_is_stale() -> None:
    readers: set[str] = set()
    declaring: set[str] = set()
    for path in src_files(STRATEGIES):
        found, declared = scan(parse_file(path))
        readers |= found
        declaring |= declared
    assert readers - declaring == set(), "set reads_raw_batch_target = True, or use target_batch"
    assert declaring - readers == set(), "drop the stale reads_raw_batch_target = True"


_LOSS = "class S:\n    def _compute_losses_impl(self, input_batch, target_batch, batch):\n        "


@pytest.mark.parametrize(
    "source",
    [
        _LOSS + 'return batch["target"]\n',
        _LOSS + 'return batch.get("target")\n',
        _LOSS + 'return read_batch_field(batch, "target")\n',
        _LOSS + 'return batch_data["target"]\n',
        _LOSS + 'return self._y(batch)\n    def _y(self, batch):\n        return batch["target"]\n',
        _LOSS + 'return helper(batch)\ndef helper(batch):\n    return batch["target"]\n',
    ],
    ids=["subscript", "get", "read_batch_field", "other-name", "own-method", "module-function"],
)
def test_a_planted_raw_read_is_caught(source: str) -> None:
    assert scan(ast.parse(source)) == ({"S"}, set())


@pytest.mark.parametrize(
    "source",
    [
        _LOSS + "return target_batch\n",
        _LOSS + 'return target_batch if target_batch is not None else batch["target"]\n',
        _LOSS + 'batch["target"] = target_batch\n',
    ],
    ids=["prepared", "prepared-with-fallback", "write"],
)
def test_a_prepared_target_read_is_not_flagged(source: str) -> None:
    assert scan(ast.parse(source)) == (set(), set())
