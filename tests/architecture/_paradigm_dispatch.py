"""AST scanner: behaviour that branches on a strategy's paradigm label.

A strategy's ``paradigm`` (and its retiring predecessor ``training.training_mode``)
is a label for reports and grouping. Behaviour comes from the strategy class and
its declared capabilities, so code that compares, tests membership of, matches on,
or indexes a table by a paradigm value is the defect this scanner reports.

**Sources** (an expression that carries a paradigm value):

* a call to :data:`SOURCE_CALLS` by name, attribute or ``as`` alias; a call to any
  helper whose name ends in a :data:`SOURCE_ATTRS` word (``self._training_mode(c)``);
  a call to a function of the same module that returns a source (``_get_mode(c)``);
* an attribute, parameter or local spelled as a :data:`SOURCE_ATTRS` word, with or
  without leading underscores (``cfg.training.training_mode``, ``def f(paradigm)``);
* that word as a string key: ``d["training_mode"]``, ``d.get("paradigm")``,
  ``getattr(x, "training_mode", ...)``;
* a local assigned from a source in the same function (``mode = str(src).lower()``).

**Sinks**: ``compare`` (``==``/``!=``/``in``/``not in``, so if/elif, ternaries,
comprehension filters and asserts alike), ``match`` (``match <source>:``),
``lookup`` (``TABLE[k]``/``TABLE.get(k)``/``getattr(obj, k)`` where the key ``k``
is a source or is built from one: ``f"{p}_loss"``, ``"x_" + p``) and ``prefix``
(``<source>.startswith(...)``).

**Allowed contexts**, explicit and exhaustive -- each is counted as a label use:

* inside the arguments of a logging/warning call (:data:`LABEL_CALLS`);
* a presence check: ``x is None``, ``x is not None``, ``x is <sentinel>``, ``if x:``,
  ``if not x:`` ask whether a label was declared, not which one, so they are not sinks;
* a grouping write: ``groups[p] = row``, ``del groups[p]``, ``groups.setdefault(p, [])``;
* a scope listed in :data:`LABEL_HOMES`, by ``path::qualname`` with its reason.

Passing, assigning or stamping a paradigm value is not a sink. A file that does not
parse is returned as an error, never skipped. Known blindness: a helper defined in
another module whose name gives no hint (``from x import get_mode``).
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._fitness_lib import parse_file, read_source, src_files

SOURCE_CALLS = frozenset(
    {"paradigm_of", "resolve_paradigm", "declared_strategy_key", "strategy_keys"}
)
SOURCE_ATTRS = frozenset({"paradigm", "training_mode"})
LABEL_CALLS = frozenset(
    {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
)
LABEL_HOMES: dict[str, str] = {
    "src/spectramr/infrastructure/validation/inference.py::derive_tags": (
        "derives the report tags of an arm; its paradigm comparisons choose a tag"
    ),
    "src/spectramr/infrastructure/training/strategy_factory.py::"
    "TrainingStrategyFactory._refuse_a_second_class": (
        "refuses a training_mode whose class is not strategy_class's; it validates the "
        "label and never chooses behaviour by it"
    ),
}
_PREFIX_METHODS = frozenset({"startswith", "endswith"})
_TAINT_METHODS = frozenset({"lower", "upper", "strip", "casefold", "replace"})
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Every source needs one of these spelled in the file, so a substring test is a
# sound prefilter: it skips three quarters of src/ before the (slow) parse.
_TOKENS = ("paradigm", "training_mode", "declared_strategy_key", "strategy_keys")


def may_contain_source(text: str) -> bool:
    return any(tok in text for tok in _TOKENS)


def _is_source_word(name: str | None) -> bool:
    return name is not None and name.lstrip("_") in SOURCE_ATTRS


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_name(fn: ast.AST) -> str | None:
    if isinstance(fn, ast.Name):
        return fn.id
    return fn.attr if isinstance(fn, ast.Attribute) else None


class _Scope:
    """Taint state of one function body (or of module or class level)."""

    def __init__(self, calls: set[str]) -> None:
        self.calls = calls
        self.tainted: set[str] = set()

    def is_source(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.tainted or _is_source_word(node.id)
        if isinstance(node, ast.Attribute):
            return _is_source_word(node.attr) or self.is_source(node.value)
        if isinstance(node, ast.Subscript):
            return _str_const(node.slice) in SOURCE_ATTRS or self.is_source(node.value)
        if isinstance(node, ast.Call):
            return self._call_is_source(node)
        if isinstance(node, ast.NamedExpr):
            return self.is_source(node.value)
        if isinstance(node, ast.BoolOp):
            return any(self.is_source(v) for v in node.values)
        if isinstance(node, ast.IfExp):
            return self.is_source(node.body) or self.is_source(node.orelse)
        return False  # f-strings, arithmetic, comparisons: a message or a sink

    def _call_is_source(self, node: ast.Call) -> bool:
        fn, name = node.func, _call_name(node.func)
        if name in self.calls or (
            name is not None and name.lstrip("_").endswith(tuple(SOURCE_ATTRS))
        ):
            return True
        if name == "getattr" and len(node.args) >= 2:
            return _str_const(node.args[1]) in SOURCE_ATTRS
        if isinstance(fn, ast.Attribute):
            if fn.attr == "get" and node.args and _str_const(node.args[0]) in SOURCE_ATTRS:
                return True
            if fn.attr in _TAINT_METHODS:
                return self.is_source(fn.value)
        return name == "str" and bool(node.args) and self.is_source(node.args[0])


class _Body:
    """One scope: its qualname, its definition node, its own nodes, label-call nodes."""

    def __init__(self, qualname: str, node: ast.AST) -> None:
        self.qualname, self.node = qualname, node
        self.nodes: list[ast.AST] = []
        self.exempt: set[int] = set()


def _index(tree: ast.Module) -> tuple[list[_Body], set[str]]:
    """One DFS: every node assigned to its scope (lambdas stay in their enclosing
    scope), label-call descendants marked, and source ``as`` aliases collected."""
    aliases: set[str] = set()
    bodies = [_Body("<module>", tree)]
    stack: list[tuple[ast.AST, _Body, str, bool]] = [
        (c, bodies[0], "", False) for c in ast.iter_child_nodes(tree)
    ]
    while stack:
        node, body, prefix, in_label = stack.pop()
        body.nodes.append(node)
        if in_label:
            body.exempt.add(id(node))
        if isinstance(node, ast.ImportFrom):
            aliases.update(a.asname for a in node.names if a.name in SOURCE_CALLS and a.asname)
        if isinstance(node, _SCOPE_NODES):
            inner = _Body(f"{prefix}{node.name}", node)
            bodies.append(inner)
            stack.extend(
                (c, inner, f"{inner.qualname}.", False) for c in ast.iter_child_nodes(node)
            )
            continue
        label = in_label or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in LABEL_CALLS
        )
        if label:
            body.exempt.add(id(node))
        stack.extend((c, body, prefix, label) for c in ast.iter_child_nodes(node))
    return bodies, aliases


def _taint(nodes: list[ast.AST], scope: _Scope) -> None:
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and n.value:
                targets, value = [n.target], n.value
            else:
                continue
            if not scope.is_source(value):
                continue
            for leaf in (x for t in targets for x in ast.walk(t)):
                if isinstance(leaf, ast.Name) and leaf.id not in scope.tainted:
                    scope.tainted.add(leaf.id)
                    changed = True


def _key_has_source(key: ast.AST, scope: _Scope) -> bool:
    """A key built from a paradigm (``f"{p}_loss"``, ``"x_" + p``) still dispatches on it."""
    return any(scope.is_source(x) for x in ast.walk(key))


def _sink_kind(node: ast.AST, scope: _Scope) -> str | None:
    if isinstance(node, ast.Compare):
        none_only = all(isinstance(c, ast.Constant) and c.value is None for c in node.comparators)
        # Identity against a bare-name sentinel (``is ABSENT``) asks whether a label exists;
        # ``is Paradigm.GAN`` names a value, so an attribute comparator stays a sink.
        identity_only = all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops) and all(
            isinstance(c, ast.Name) for c in node.comparators
        )
        if (
            not none_only
            and not identity_only
            and any(scope.is_source(x) for x in [node.left, *node.comparators])
        ):
            return "compare"
    elif isinstance(node, ast.Match) and scope.is_source(node.subject):
        return "match"
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return "lookup" if _key_has_source(node.slice, scope) else None
    elif isinstance(node, ast.Call) and _call_name(node.func) == "getattr" and len(node.args) >= 2:
        return "lookup" if _key_has_source(node.args[1], scope) else None
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "get" and node.args and _key_has_source(node.args[0], scope):
            return "lookup"
        if node.func.attr in _PREFIX_METHODS and scope.is_source(node.func.value):
            return "prefix"
    return None


def _analyse(tree: ast.Module) -> list[tuple[_Body, _Scope]]:
    """Per-scope taint, with same-module wrappers promoted to sources."""
    bodies, aliases = _index(tree)
    calls = set(SOURCE_CALLS) | aliases
    while True:
        states = []
        for body in bodies:
            scope = _Scope(calls)
            _taint(body.nodes, scope)
            states.append((body, scope))
        wrappers = {
            body.node.name
            for body, scope in states
            if isinstance(body.node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                isinstance(n, ast.Return) and n.value is not None and scope.is_source(n.value)
                for n in body.nodes
            )
        }
        if wrappers <= calls:
            return states
        calls |= wrappers


def find_paradigm_branches(tree: ast.Module) -> tuple[list[tuple[str, int, str]], int]:
    """``([(qualname, lineno, kind), ...], label_uses)`` for one module.

    ``label_uses`` counts sinks suppressed by an allowed context (a logging call),
    so the inventory can report labelling against behaviour from the same pass.
    """
    hits: list[tuple[str, int, str]] = []
    label_uses = 0
    for body, scope in _analyse(tree):
        for n in body.nodes:
            kind = _sink_kind(n, scope)
            if kind is None:
                continue
            if id(n) in body.exempt:
                label_uses += 1
            else:
                hits.append((body.qualname, getattr(n, "lineno", 0), kind))
    return hits, label_uses


def scan_paradigm_branches(src_root: Path, repo_root: Path) -> tuple[set[str], list[str], int]:
    """``(offenders, unparseable, label_uses)`` over ``src_root``.

    An offender is ``<path>::<qualname> (<n> branches)``, one per scope, so the
    branch count is the ratcheted measurement. Sinks in a :data:`LABEL_HOMES`
    scope are counted as label uses.
    """
    offenders: set[str] = set()
    errors: list[str] = []
    label_uses = 0
    for path in src_files(src_root):
        rel = path.relative_to(repo_root).as_posix()
        try:
            if not may_contain_source(read_source(path)):
                continue
            tree = parse_file(path)
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        hits, labels = find_paradigm_branches(tree)
        label_uses += labels
        counts: dict[str, int] = {}
        for qualname, _line, _kind in hits:
            if f"{rel}::{qualname}" in LABEL_HOMES:
                label_uses += 1
            else:
                counts[qualname] = counts.get(qualname, 0) + 1
        offenders.update(f"{rel}::{q} ({n} branches)" for q, n in counts.items())
    return offenders, errors, label_uses
