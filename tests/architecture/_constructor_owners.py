"""AST scanner for the constructor-owner gate (``test_constructor_owners.py``).

A rule names one SSOT component -- a class, a factory function, or a method such as
``TrainingSettings.from_yaml`` -- by its *defining* module, and the scanner reports
every call to it under ``src/spectramr``. A call is attributed by resolving the
callee through the file's imports, never by matching text:

* ``from m import Cls``, ``from m import Cls as X``, ``import m as mm; mm.Cls()``,
  relative imports, and imports inside a function body;
* package re-exports (``from .mod import Cls`` in an ``__init__``, including one
  inside a lazy ``__getattr__``), followed to the defining module; a re-export the
  scanner cannot follow (a lazy name -> module table) falls back to the name;
* rebinding (``X = Cls``), ``getattr(m, "Cls")(...)`` and subclasses of a target.

A call whose head cannot be resolved (``self.anything.Cls(...)``) matches on the
final name alone. That is a deliberate false-positive polarity: loud-wrong beats
silently-blind. Not covered: a class passed as a value and called elsewhere
(``partial(Cls)``, ``register_service(I, Cls)``), and ``importlib`` by string.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ._fitness_lib import parse_file

Target = tuple[str, str]  # (defining module, top-level name)


@dataclass(frozen=True)
class Rule:
    """One SSOT component and the sites that may call it.

    ``calls``: the call shapes that construct it -- ``""`` calls the target itself,
    any other entry is a method called on it (``from_yaml``, ``model_validate``), or,
    when ``any_receiver``, on any receiver (a service method reached through DI).
    ``owners``: ``(path, enclosing qualname, reason)``; the first is the owner.
    ``scope``: only files under this path prefix are checked.
    ``route``: where a violation is told to go when that is not an owner site (a
    registry that builds the component from a name the scanner cannot follow).
    """

    key: str
    target: Target
    owners: tuple[tuple[str, str, str], ...] = ()
    calls: tuple[str, ...] = ("",)
    any_receiver: bool = False
    scope: str = "src/spectramr/"
    route: str = ""


@dataclass
class _Module:
    rel: str
    tree: ast.Module
    calls: list[ast.Call] = field(default_factory=list)
    defines: set[str] = field(default_factory=set)
    reexports: dict[str, Target] = field(default_factory=dict)
    bases: dict[str, list[ast.expr]] = field(default_factory=dict)
    names: dict[str, Target] = field(default_factory=dict)
    imported_modules: dict[str, str] = field(default_factory=dict)


def module_name(rel: str) -> str:
    """``src/spectramr/a/b.py`` -> ``spectramr.a.b``; an ``__init__`` names its package."""
    parts = Path(rel).with_suffix("").parts
    parts = parts[1:] if parts and parts[0] == "src" else parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _from_module(node: ast.ImportFrom, here: str, is_pkg: bool) -> str:
    if not node.level:
        return node.module or ""
    base = here.split(".") if is_pkg else here.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def _index(mod: _Module) -> None:
    """One walk: definitions, imports (any depth), ``X = Y`` rebinds and every call."""
    here, is_pkg = module_name(mod.rel), mod.rel.endswith("__init__.py")
    for node in mod.tree.body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            mod.defines.add(node.name)
            if isinstance(node, ast.ClassDef):
                mod.bases[node.name] = list(node.bases)
    mod.names = {n: (here, n) for n in mod.defines}
    rebinds: list[ast.Assign] = []
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.Call):
            mod.calls.append(node)
        elif isinstance(node, ast.ImportFrom):
            src = _from_module(node, here, is_pkg)
            for a in node.names:
                local = a.asname or a.name
                mod.names[local] = (src, a.name)
                mod.reexports.setdefault(local, (src, a.name))
                mod.imported_modules[local] = f"{src}.{a.name}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                local = a.asname or a.name.split(".")[0]
                mod.imported_modules[local] = a.name if a.asname else local
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            rebinds.append(node)
    for node in rebinds:  # ``Alias = Cls`` binds ``Alias`` to what ``Cls`` names
        hit = mod.names.get(node.value.id)  # type: ignore[attr-defined]
        if hit:
            mod.names.update({t.id: hit for t in node.targets if isinstance(t, ast.Name)})


class Scanner:
    """One pass over a set of parsed files; :meth:`sites` answers per rule."""

    def __init__(self, files: dict[str, str | Path], rules: tuple[Rule, ...]) -> None:
        """``files`` maps a repo-relative name to its source text or to the file itself."""
        self.rules = rules
        self.unparseable: list[str] = []
        self.modules: dict[str, _Module] = {}
        for rel, src in sorted(files.items()):
            try:
                tree = parse_file(src) if isinstance(src, Path) else ast.parse(src, filename=rel)
                mod = _Module(rel, tree)
            except SyntaxError as exc:
                self.unparseable.append(f"{rel}: could not parse ({exc.msg})")
                continue
            _index(mod)
            self.modules[module_name(rel)] = mod
        self._targets = {r.key: self._expand(r.target) for r in rules}
        self._final_names = {t[1] for ts in self._targets.values() for t in ts} | {
            m for r in rules for m in r.calls if m
        }

    def canonical(self, target: Target, depth: int = 0) -> Target:
        """Follow re-exports until the module that defines the name."""
        mod = self.modules.get(target[0])
        if mod is None or target[1] in mod.defines or depth > 8:
            return target
        nxt = mod.reexports.get(target[1])
        return self.canonical(nxt, depth + 1) if nxt else target

    def _expand(self, target: Target) -> set[Target]:
        """The target plus every class in the scanned tree that subclasses it."""
        found = {target}
        changed = True
        while changed:
            changed = False
            for name, mod in self.modules.items():
                for cls, bases in mod.bases.items():
                    if (name, cls) in found:
                        continue
                    if any(
                        self._resolve(b, mod.names, mod.imported_modules) in found for b in bases
                    ):
                        found.add((name, cls))
                        changed = True
        return found

    def _resolve(
        self, node: ast.expr, names: dict[str, Target], modules: dict[str, str]
    ) -> Target | None:
        if isinstance(node, ast.Name):
            hit = names.get(node.id)
            return self.canonical(hit) if hit else None
        if isinstance(node, ast.Attribute):
            head = _dotted(node.value)
            if head is None:
                return None
            first, _, rest = head.partition(".")
            if first in modules:
                return self.canonical((".".join(filter(None, [modules[first], rest])), node.attr))
        return None

    def sites(self) -> dict[str, Counter[tuple[str, str]]]:
        """``rule key -> Counter((rel, enclosing qualname))`` over every scanned file."""
        out: dict[str, Counter[tuple[str, str]]] = {r.key: Counter() for r in self.rules}
        for mod in self.modules.values():
            names, modules = mod.names, mod.imported_modules
            rules = [r for r in self.rules if mod.rel.startswith(r.scope)]
            # Cheap pre-filter: only a call whose last name is a target, a method, or a
            # local alias of a target can match; resolution runs on those alone.
            wanted = self._final_names | {
                local for local, t in names.items() if self.canonical(t)[1] in self._final_names
            }
            owner: dict[int, str] | None = None
            for node in mod.calls:
                if _final_name(node.func) not in wanted:
                    continue
                for rule in rules:
                    if self._matches(rule, node, names, modules):
                        owner = _enclosing(mod.tree) if owner is None else owner
                        out[rule.key][(mod.rel, owner.get(node.lineno, "<module>"))] += 1
        return out

    def _matches(
        self, rule: Rule, call: ast.Call, names: dict[str, Target], modules: dict[str, str]
    ) -> bool:
        targets = self._targets[rule.key]
        func = _unwrap_getattr(call.func)
        if "" in rule.calls and self._callee_is(func, targets, names, modules):
            return True
        if not (isinstance(func, ast.Attribute) and func.attr in rule.calls):
            return False
        return rule.any_receiver or self._callee_is(
            _unwrap_getattr(func.value), targets, names, modules
        )

    def _callee_is(
        self,
        node: ast.expr,
        targets: set[Target],
        names: dict[str, Target],
        modules: dict[str, str],
    ) -> bool:
        resolved = self._resolve(node, names, modules)
        if resolved is not None:
            if resolved in targets:
                return True
            # An import that ends in a scanned module neither defining nor importing
            # the name (a lazy lookup table) is unresolved: fall back to the name.
            dead_end = (
                resolved[0] in self.modules and resolved[1] not in self.modules[resolved[0]].defines
            )
            return dead_end and any(resolved[1] == t[1] for t in targets)
        # Unresolvable head: match on the final name (loud-wrong over silently-blind).
        if isinstance(node, ast.Attribute):
            return any(node.attr == t[1] for t in targets)
        return False


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _final_name(node: ast.expr) -> str | None:
    node = _unwrap_getattr(node)
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _unwrap_getattr(node: ast.expr) -> ast.expr:
    """``getattr(m, "Cls")`` -> the attribute node ``m.Cls``."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        return ast.Attribute(value=node.args[0], attr=node.args[1].value, ctx=ast.Load())
    return node


def _enclosing(tree: ast.Module) -> dict[int, str]:
    """Line -> innermost enclosing ``Class.method`` qualname (widest spans first)."""
    spans: list[tuple[int, int, str]] = []

    def descend(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                descend(child, f"{prefix}{child.name}.")
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                qual = f"{prefix}{child.name}"
                spans.append((child.lineno, child.end_lineno or child.lineno, qual))
                descend(child, f"{qual}.")
            else:
                descend(child, prefix)

    descend(tree, "")
    owner: dict[int, str] = {}
    for start, end, qual in sorted(spans, key=lambda s: s[1] - s[0], reverse=True):
        for line in range(start, end + 1):
            owner[line] = qual
    return owner
