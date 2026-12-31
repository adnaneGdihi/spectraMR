"""Engine terms whose weight the code fixes instead of the arm's configuration."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

_WEIGHT_ARGUMENT = {"Term": "weight", "ValueTerm": "coefficient", "PredictionTerm": "coefficient"}


class FixedWeight(NamedTuple):
    """One term: ``file::owner::column`` and the weight it was given."""

    site: str
    weight: str


def _called_name(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


def _number(node: ast.AST | None) -> float | None:
    """The value of a numeric literal, signed or not."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _number(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    return None


def _assigned(tree: ast.AST) -> dict[str, list[ast.expr]]:
    """Every value bound to a name or to ``self.<name>``, under the bare name."""
    values: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign | ast.AugAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            name = getattr(target, "attr", None) or getattr(target, "id", None)
            if name:
                values.setdefault(name, []).append(value)
    for name in _copied_by_setattr(tree):
        values.setdefault(name, []).append(ast.Name("a value read at run time"))
    return values


def _copied_by_setattr(tree: ast.AST) -> set[str]:
    """Names a ``setattr(self, <variable>, ...)`` may bind: the strings of its class."""
    names: set[str] = set()
    for scope in ast.walk(tree):
        if not isinstance(scope, ast.ClassDef):
            continue
        nodes = list(ast.walk(scope))
        if any(isinstance(n, ast.Call) and _called_name(n) == "setattr" for n in nodes):
            names |= {
                n.value for n in nodes if isinstance(n, ast.Constant) and type(n.value) is str
            }
    return names


def _is_fixed(node: ast.expr, assigned: dict[str, list[ast.expr]], depth: int = 0) -> bool:
    """A literal other than 0, or a name every assignment in the file binds to one."""
    number = _number(node)
    if number is not None:
        return number != 0
    if isinstance(node, ast.BinOp):
        return _is_fixed(node.left, assigned, depth) and _is_fixed(node.right, assigned, depth)
    own = isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "self"
    if not (own or isinstance(node, ast.Name)) or depth > 3:
        return False
    bound = assigned.get(node.attr if isinstance(node, ast.Attribute) else node.id, [])
    return bool(bound) and all(_is_fixed(value, assigned, depth + 1) for value in bound)


def fixed_weights(source: str, file: str) -> list[FixedWeight]:
    """The terms of ``source`` whose weight no configuration can change."""
    tree = ast.parse(source)
    assigned = _assigned(tree)
    found: list[FixedWeight] = []

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, ast.ClassDef):
            owner = node.name
        if isinstance(node, ast.Call) and (argument := _WEIGHT_ARGUMENT.get(_called_name(node))):
            given = {k.arg: k.value for k in node.keywords}
            given |= dict(zip(("name", "of", argument), node.args, strict=False))
            weight = given.get(argument)
            if weight is None or _is_fixed(weight, assigned):
                column = ast.unparse(given["name"]) if "name" in given else "?"
                site = f"{file}::{owner}::{column}"
                found.append(
                    FixedWeight(site, "default" if weight is None else ast.unparse(weight))
                )
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, "-")
    return found


def scan(root: Path) -> list[FixedWeight]:
    """:func:`fixed_weights` of every strategy module under ``root``, the engine excluded."""
    files = [f for f in sorted(root.rglob("*.py")) if "engine" not in f.relative_to(root).parts]
    return [
        site
        for f in files
        for site in fixed_weights(f.read_text(encoding="utf-8"), str(f.relative_to(root)))
    ]
