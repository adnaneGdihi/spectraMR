"""String keys a function reads out of a mapping, by literal or through a table of literals.

One AST reading for ``constructor_schema``: the keys an ``__init__`` reads from its ``**kwargs``.
"""

from __future__ import annotations

import ast

__all__ = ["READ_METHODS", "literal_reads", "table_driven_reads"]

READ_METHODS = {"get", "pop", "setdefault"}
_ITEMS, _VALUES = "items", "values"


def string_tables(tree: ast.Module) -> dict[str, tuple[set[str], set[str]]]:
    """Module-level ``NAME = {...}`` / ``(...)`` literals as ``(keys, values)`` of strings.

    A sequence or set contributes its elements as keys. ``frozenset({...})`` and an
    annotated assignment are read the same way.
    """
    tables: dict[str, tuple[set[str], set[str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords:
            value = value.args[0]  # frozenset({...}) / tuple([...])
        keys: set[str] = set()
        values: set[str] = set()
        if isinstance(value, ast.Dict):
            pairs = zip(value.keys, value.values, strict=True)
            for key, item in pairs:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    values.add(item.value)
        elif isinstance(value, ast.Tuple | ast.List | ast.Set):
            keys = {
                e.value
                for e in value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            }
        if keys or values:
            tables[target.id] = (keys, values)
    return tables


def loop_bindings(
    target: ast.expr, iterable: ast.expr, tables: dict[str, tuple[set[str], set[str]]]
) -> dict[str, set[str]]:
    """Loop variable -> the table strings it ranges over, for ``for x in TABLE[.items()]``."""
    method = None
    if (
        isinstance(iterable, ast.Call)
        and isinstance(iterable.func, ast.Attribute)
        and not iterable.args
    ):
        method, iterable = iterable.func.attr, iterable.func.value
    if not isinstance(iterable, ast.Name) or iterable.id not in tables:
        return {}
    keys, values = tables[iterable.id]
    if method == _ITEMS:
        if isinstance(target, ast.Tuple) and len(target.elts) == 2:
            pair = zip(target.elts, (keys, values), strict=True)
            return {elt.id: strings for elt, strings in pair if isinstance(elt, ast.Name)}
        return {}
    if isinstance(target, ast.Name):
        return {target.id: values if method == _VALUES else keys}
    return {}


def table_driven_reads(
    tree: ast.Module, scope: ast.AST | None = None, receiver: str | None = None
) -> set[str]:
    """Strings read through a loop over a module-level table.

    ``{f: kw.get(key) for f, key in KEYS.items()}`` reads every value of ``KEYS``,
    and ``for k in NAMES: kw.pop(k)`` every element of ``NAMES``. A literal scan
    sees neither, and reported 284 reverse-physics declarations as unread.
    """
    tables = string_tables(tree)
    if not tables:
        return set()
    found: set[str] = set()
    for node in ast.walk(scope if scope is not None else tree):
        if isinstance(node, ast.For):
            loops, body = [(node.target, node.iter)], node.body
        elif isinstance(node, ast.ListComp | ast.SetComp | ast.GeneratorExp):
            loops, body = [(g.target, g.iter) for g in node.generators], [node.elt]
            body += [cond for g in node.generators for cond in g.ifs]
        elif isinstance(node, ast.DictComp):
            loops, body = [(g.target, g.iter) for g in node.generators], [node.key, node.value]
            body += [cond for g in node.generators for cond in g.ifs]
        else:
            continue
        bound: dict[str, set[str]] = {}
        for target, iterable in loops:
            bound.update(loop_bindings(target, iterable, tables))
        if not bound:
            continue
        for stmt in body:
            for inner in ast.walk(stmt):
                name = None
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr in READ_METHODS
                    and (receiver is None or _is_name(inner.func.value, receiver))
                    and inner.args
                    and isinstance(inner.args[0], ast.Name)
                ):
                    name = inner.args[0].id
                elif (
                    isinstance(inner, ast.Subscript)
                    and isinstance(inner.slice, ast.Name)
                    and (receiver is None or _is_name(inner.value, receiver))
                ):
                    name = inner.slice.id
                elif (
                    isinstance(inner, ast.Compare)
                    and isinstance(inner.left, ast.Name)
                    and receiver is None
                    and any(isinstance(op, ast.In | ast.NotIn) for op in inner.ops)
                ):
                    name = inner.left.id
                if name in bound:
                    found |= bound[name]
    return found


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def literal_reads(scope: ast.AST, receiver: str) -> set[str]:
    """Strings read as ``receiver.get/pop/setdefault("k")`` or ``receiver["k"]`` inside ``scope``."""
    found: set[str] = set()
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in READ_METHODS
            and _is_name(node.func.value, receiver)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            found.add(node.args[0].value)
        elif (
            isinstance(node, ast.Subscript)
            and _is_name(node.value, receiver)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            found.add(node.slice.value)
    return found
