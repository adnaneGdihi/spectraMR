"""Scanner: host syncs in the per-iteration body of the training pipeline (rule 9).

``test_training_loop_discipline`` audits the strategy hooks reachable from
``train_step``; this module audits the loop that calls them, in
``pipelines/training_loop.py``. The vocabulary (banned attributes, truth-forcing
``if`` tests) is imported from that module, so the rule has one definition.

**What is per-iteration.** :data:`PER_ITERATION_SCOPES` declares it. A
:class:`Scope` with ``loop_target`` names the ``for <loop_target> in ...`` loop
inside a function; one with ``loop_target=None`` makes a whole function body
per-iteration. Module-level functions (and functions nested in the scope's
function) called by bare name from that region are followed transitively, so a
split that moves the body into ``_run_training_iteration`` stays audited before
anyone edits the list. When ``_execute_training_loop`` is split, replace its entry
with ``Scope("<iteration function>", None)`` (or keep the loop entry on the
function that still owns the ``for``); a declared scope that matches no loop, or
more than one, raises instead of scanning nothing.

**What is gated.** A sync is allowed inside a block that does not run every step:

* the body of an ``if`` whose test is a gate: a name in :data:`GATE_NAMES`, or
  ``iteration % N == M``; an ``and`` with one gate conjunct; an ``or`` whose
  every disjunct is a gate. ``not <gate>`` and the ``else`` of a gate are not gated;
* an ``if``/``else`` branch or ``except`` handler that ends in ``raise``, or in a
  ``break``/``return`` of the iteration loop itself (not of an inner loop or helper);
* ``float(x)`` in the ``else`` of ``isinstance(x, ...Tensor)``: ``x`` is a host value.

**Across files.** The scan takes every source of the loop package at once. A bare-name call
resolved through ``from .x import f`` / ``from spectramr.pipelines.training.loop.x import f [as g]``,
and ``x.f(...)`` where ``x`` is an imported sibling module, is followed into that file with the
call-site gate. An import from the pipeline family that matches no scanned file is *unresolved*
and listed in :attr:`ScanResult.unresolved`, so a stage that dropped out of the scan is visible.
A followed stage's ``return StepOutcome.STOP`` ends the run exactly like a ``break``. Gates stay
bare names: ``if plan.time_for_eval:`` is deliberately not a gate.

**Blind to:** method calls (``strategy.X``, ``nonfinite_monitor.end_step``,
``step0.finish_train_step``), functions imported from other modules
(``ema_should_update``, ``reject_targetless_samples``), and
the type of a ``float()``/``bool()``/``int()`` argument, which the AST cannot see, an
aliased truth-forcing predicate (``from torch import isnan as _n``), and a ``raise``
caught by a handler inside the same step (it is still read as ending the run).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath

from .test_training_loop_discipline import BANNED_ATTRS, _forced_sync_in_test


@dataclass(frozen=True)
class Scope:
    function: str
    loop_target: str | None
    path: str | None = None  # the scanned file holding ``function``; None means the only one


PER_ITERATION_SCOPES: tuple[Scope, ...] = (Scope("_execute_training_loop", "iteration"),)

#: Names whose truth means "this is not an ordinary step"; the value is the report label.
GATE_NAMES: dict[str, str] = {
    "is_sanity_check": "sanity-mode",
    "is_first_iteration": "first-iteration",
    "is_last_iteration": "end-of-run",
    "wall_clock_yield": "end-of-run",
    "time_for_eval": "eval-interval",
    "loss_row_due": "log-interval",
    "periodic_save_due": "checkpoint-interval",
    "is_epoch_end": "epoch-boundary",
}
ITERATION_NAMES: frozenset[str] = frozenset({"iteration"})
#: Imports from these prefixes are the loop family: one that matches no scanned file is unresolved.
FAMILY_PREFIXES: tuple[str, ...] = (
    "spectramr.pipelines.training",
)
STOP_NAME = "STOP"
SCALAR_CASTS: frozenset[str] = frozenset({"float", "bool", "int"})
_EMPTY_CACHE = "empty_cache"


@dataclass(frozen=True)
class Finding:
    scope: str  # function the sync is written in
    call: str
    line: int
    gate: str | None  # None == runs every step
    via: tuple[str, ...] = field(default=())  # call sites that reach a helper
    file: str = ""  # the scanned file the sync is written in


def _is_stop(value: ast.expr | None) -> bool:
    """``STOP`` or ``<anything>.STOP``: the sentinel a stage returns instead of ``break``."""
    return (isinstance(value, ast.Name) and value.id == STOP_NAME) or (
        isinstance(value, ast.Attribute) and value.attr == STOP_NAME
    )


def _is_mod_gate(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.BinOp)
        and isinstance(test.left.op, ast.Mod)
        and isinstance(test.left.left, ast.Name)
        and test.left.left.id in ITERATION_NAMES
        and all(isinstance(op, ast.Eq) for op in test.ops)
    )


def gate_of(test: ast.expr) -> str | None:
    """The label of the gate ``test`` establishes for an ``if`` body, or ``None``."""
    if isinstance(test, ast.Name):
        return GATE_NAMES.get(test.id)
    if _is_mod_gate(test):
        return "iteration-interval"
    if isinstance(test, ast.BoolOp):
        labels = [gate_of(v) for v in test.values]
        if isinstance(test.op, ast.And):
            return next((g for g in labels if g), None)
        return labels[0] if all(labels) else None
    return None


def _host_names(test: ast.expr) -> set[str]:
    """Names a ``isinstance(x, <...>Tensor)`` test proves are tensors (so the else is host)."""
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "isinstance"
        and len(test.args) == 2
        and isinstance(test.args[0], ast.Name)
        and "Tensor" in ast.unparse(test.args[1])
    ):
        return {test.args[0].id}
    return set()


class _Visitor:
    def __init__(self, scanner: _Scanner, scope: str, in_region: bool) -> None:
        self.s, self.scope, self.in_region = scanner, scope, in_region
        self.depth = 0  # loops nested inside the iteration loop

    def terminal(self, block: list[ast.stmt] | ast.expr) -> str | None:
        """``end-of-run`` if ``block`` ends the run: raise, or break/return of the step loop."""
        if not isinstance(block, list) or not block:  # an IfExp branch is never terminal
            return None
        last = block[-1]
        ends_step_loop = self.in_region and (
            isinstance(last, ast.Return) or (isinstance(last, ast.Break) and self.depth == 0)
        )
        returns_stop = isinstance(last, ast.Return) and _is_stop(last.value)
        ends = isinstance(last, ast.Raise) or ends_step_loop or returns_stop
        return "end-of-run" if ends else None

    def block(self, stmts: list[ast.stmt], gate: str | None, host: frozenset[str]) -> None:
        for st in stmts:
            self.node(st, gate, host)

    def branch(self, test: ast.expr, body, orelse, gate, host) -> None:
        g_body = gate or gate_of(test) or self.terminal(body)
        g_else = gate or self.terminal(orelse)
        h_else = host | _host_names(test)
        self.node(test, gate, host)
        if isinstance(body, list):
            self.block(body, g_body, host)
            self.block(orelse, g_else, h_else)
        else:  # IfExp
            self.node(body, g_body, host)
            self.node(orelse, g_else, h_else)

    def node(self, n: ast.AST, gate: str | None, host: frozenset[str]) -> None:
        if isinstance(n, ast.If):
            label = _forced_sync_in_test(n.test)
            if label:
                self.s.add(self.scope, label, n.lineno, gate)
            return self.branch(n.test, n.body, n.orelse, gate, host)
        if isinstance(n, ast.IfExp):
            return self.branch(n.test, n.body, n.orelse, gate, host)
        if isinstance(n, ast.Try):
            self.block(n.body, gate, host)
            for h in n.handlers:
                self.block(h.body, gate or self.terminal(h.body), host)
            self.block(n.orelse, gate, host)
            return self.block(n.finalbody, gate, host)
        if isinstance(n, ast.Call):
            self.call(n, gate, host)
        saved = self.in_region, self.depth
        if isinstance(n, ast.For | ast.AsyncFor | ast.While):
            self.depth += 1  # a break in here leaves only this inner loop
        elif isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            self.in_region = False  # its return/break end the def, not the run
        for child in ast.iter_child_nodes(n):
            self.node(child, gate, host)
        self.in_region, self.depth = saved

    def call(self, n: ast.Call, gate: str | None, host: frozenset[str]) -> None:
        f, label = n.func, None
        if isinstance(f, ast.Attribute):
            if f.attr in BANNED_ATTRS or f.attr == _EMPTY_CACHE:
                label = f"{f.attr}()"
                inner = f.value  # .cpu().numpy() is one transfer: report the outermost only
                while isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                    self.s.consumed.add(id(inner))
                    inner = inner.func.value
            elif isinstance(f.value, ast.Name) and f.value.id in self.s.cur.modules:
                self.s.follow_import(self.s.cur.modules[f.value.id], f.attr, gate, self.scope, n)
            elif f.attr == "to" and any(
                isinstance(a, ast.Constant) and a.value == "cpu"
                for a in [*n.args[:1], *(k.value for k in n.keywords if k.arg == "device")]
            ):
                label = "to(cpu)"
        elif isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "getattr":
            name = f.args[1] if len(f.args) > 1 else None
            if isinstance(name, ast.Constant) and (
                name.value in BANNED_ATTRS or name.value == _EMPTY_CACHE
            ):
                label = f"getattr({name.value!r})()"
        elif isinstance(f, ast.Name):
            real = self.s.cur.aliases.get(f.id, f.id)
            if real == _EMPTY_CACHE:
                label = "empty_cache()"
            elif f.id in SCALAR_CASTS and n.args and not isinstance(n.args[0], ast.Constant):
                arg = n.args[0]
                if not (isinstance(arg, ast.Name) and arg.id in host):
                    label = f"{f.id}(<expr>)"
            elif f.id in self.s.cur.helpers:
                self.s.follow(self.s.cur, f.id, gate, (*self.s.via, f"{self.scope}:{n.lineno}"))
            elif f.id in self.s.cur.imports:
                module, name = self.s.cur.imports[f.id]
                self.s.follow_import(module, name, gate, self.scope, n)
        if label and id(n) not in self.s.consumed:
            self.s.add(self.scope, label, n.lineno, gate)


@dataclass
class _Module:
    path: str
    dotted: str
    helpers: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    aliases: dict[str, str]  # local name -> imported name (``empty_cache`` through an alias)
    imports: dict[str, tuple[str, str]]  # local name -> (module, name) of ``from m import name``
    modules: dict[str, str]  # local name -> module of ``import m as x`` / ``from p import x``


def _dotted(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if "spectramr" in parts:
        parts = parts[parts.index("spectramr") :]
    return ".".join(p for p in parts if p != "__init__")


def _load(path: str, source: str, known: set[str]) -> _Module:
    tree = ast.parse(source, filename=path)  # a parse failure raises; never skipped
    dotted = _dotted(path)
    package = dotted if PurePosixPath(path).name == "__init__.py" else dotted.rpartition(".")[0]
    imports: dict[str, tuple[str, str]] = {}
    modules: dict[str, str] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    modules[a.asname] = a.name
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                up = package.rsplit(".", n.level - 1)[0] if n.level > 1 else package
                base = f"{up}.{base}" if base else up
            for a in n.names:
                local = a.asname or a.name
                if f"{base}.{a.name}" in known:  # a sibling module, not a function
                    modules[local] = f"{base}.{a.name}"
                else:
                    imports[local] = (base, a.name)
    return _Module(
        path,
        dotted,
        {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)},
        {
            a.asname or a.name: a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom)
            for a in n.names
        },
        imports,
        modules,
    )


@dataclass
class ScanResult:
    findings: list[Finding]
    unresolved: list[str]  # family imports called from the region that match no scanned file
    followed: list[ast.FunctionDef | ast.AsyncFunctionDef]  # every function the scan entered


class _Scanner:
    def __init__(self, mods: dict[str, _Module]) -> None:
        self.mods = mods
        self.by_dotted = {m.dotted: m for m in mods.values()}
        self.cur = next(iter(mods.values()))
        self.found: dict[tuple[str, str, int, str], Finding] = {}
        self.consumed: set[int] = set()
        self.seen: set[tuple[str, str, bool]] = set()
        self.via: tuple[str, ...] = ()
        self.unresolved: list[str] = []
        self.followed: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def add(self, scope: str, call: str, line: int, gate: str | None) -> None:
        key = (self.cur.path, scope, line, call)
        old = self.found.get(key)
        if old is None or (old.gate is not None and gate is None):  # ungated anywhere wins
            self.found[key] = Finding(scope, call, line, gate, self.via, self.cur.path)

    def follow(self, mod: _Module, name: str, gate: str | None, via: tuple[str, ...]) -> None:
        if (mod.path, name, gate is None) in self.seen:
            return
        self.seen.add((mod.path, name, gate is None))
        saved, self.via, saved_cur = self.via, via, self.cur
        self.cur = mod
        fn = mod.helpers[name]
        self.followed.append(fn)
        _Visitor(self, name, in_region=False).block(fn.body, gate, frozenset())
        self.via, self.cur = saved, saved_cur

    def follow_import(self, module: str, name: str, gate: str | None, scope: str, n: ast.Call):
        target = self.by_dotted.get(module)
        if target is not None:
            if name in target.helpers:
                self.follow(target, name, gate, (*self.via, f"{scope}:{n.lineno}"))
            return
        if module.startswith(FAMILY_PREFIXES):
            self.unresolved.append(f"{self.cur.path}:{n.lineno} {module}.{name}")


def _region(fn: ast.FunctionDef | ast.AsyncFunctionDef, scope: Scope) -> list[ast.stmt]:
    if scope.loop_target is None:
        return fn.body
    loops = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.For | ast.AsyncFor)
        and isinstance(n.target, ast.Name)
        and n.target.id == scope.loop_target
    ]
    if len(loops) != 1:
        raise LookupError(
            f"{scope} matches {len(loops)} loops in {fn.name}; it must match exactly one. "
            "Update PER_ITERATION_SCOPES (see the module docstring) instead of scanning nothing."
        )
    return loops[0].body


def scan_sources(
    sources: dict[str, str], scopes: tuple[Scope, ...] = PER_ITERATION_SCOPES
) -> ScanResult:
    """Every sync in the declared per-iteration regions, following calls across ``sources``."""
    known = {_dotted(p) for p in sources}
    mods = {p: _load(p, src, known) for p, src in sources.items()}
    scanner = _Scanner(mods)
    for scope in scopes:
        if scope.path is not None and scope.path not in mods:
            raise LookupError(f"{scope.path!r} is not among the scanned files {sorted(mods)}")
        if scope.path is not None:
            candidates = [mods[scope.path]]
        else:
            candidates = [m for m in mods.values() if scope.function in m.helpers]
        if len(candidates) != 1:
            raise LookupError(
                f"{scope.function!r} is a module-level function of {len(candidates)} scanned files"
            )
        mod = candidates[0]
        fn = mod.helpers[scope.function]
        scanner.cur = mod
        scanner.followed.append(fn)
        nested = {n.name: n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n is not fn}
        mod.helpers = {**mod.helpers, **nested}
        scanner.seen.add((mod.path, scope.function, True))
        _Visitor(scanner, scope.function, in_region=True).block(
            _region(fn, scope), None, frozenset()
        )
    found = sorted(scanner.found.values(), key=lambda f: (f.file, f.scope, f.line, f.call))
    return ScanResult(found, sorted(set(scanner.unresolved)), scanner.followed)


def scan_loop_body_syncs(
    source: str, filename: str, scopes: tuple[Scope, ...] = PER_ITERATION_SCOPES
) -> list[Finding]:
    """Every sync in the declared per-iteration regions of one ``source``, gated or not."""
    found = scan_sources({filename: source}, scopes).findings
    return [replace(f, file="") for f in found]  # one file: the caller names it


def baseline_entries(findings: list[Finding], file: str) -> set[str]:
    """Ungated findings as ratchet entries: ``<file>::<scope>::<call> (<n> sites)``."""
    counts: dict[str, int] = {}
    for f in findings:
        if f.gate is None:
            key = f"{f.file or file}::{f.scope}::{f.call}"
            counts[key] = counts.get(key, 0) + 1
    return {f"{k} ({n} sites)" for k, n in counts.items()}
