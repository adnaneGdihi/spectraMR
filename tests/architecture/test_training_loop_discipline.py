"""
TASK III.2 – Training-loop performance discipline fitness function.

Enforces CLAUDE.md "Training-loop performance rules":

    No ``.item()``, ``.cpu()``, ``.tolist()``, ``.numpy()``, or
    ``torch.cuda.empty_cache()`` inside the bodies of methods named
    ``training_step``, ``train_step``, ``optimizer_step``, or
    ``compute_loss`` in files under
    ``spectramr/infrastructure/training/strategies/``.

These calls synchronise the GPU and kill throughput.

The composed step engine (``strategies/engine/``) is per-step by construction
(its parts keep no per-step state), so every function there is audited, under any
name, except the body of ``__init__``/``__post_init__``; lambdas and nested
defs written in those still count, because they run later.

A strategy's ``_plan_step`` is a further root: it and every same-module function
it calls or passes on (a term's helper) run in the step.

Blind to: helpers a part calls outside ``engine/``, a term helper defined in
another module, a banned method bound to a
name first (``f = x.item; f()``), and ``getattr`` with a computed name.

AST detection: the test walks into *method bodies* specifically — docstrings
that mention ``.item()`` are not flagged (they don't generate call nodes).

Gate test (fast, always runs):
    Fail on any violation not in _known_violations.json["training_loop"].

Cleanup tracker (slow, opt-in with -m slow):
    Fails until all known violations are fixed.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from spectramr.infrastructure.training.strategies.loss_folding import STEP_HOOKS, STEP_PARTS

from ._fitness_lib import _helper_closure, parse_file, qualified_functions, src_files

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent
STRATEGIES_ROOT = REPO_ROOT / "src" / "spectramr" / "infrastructure" / "training" / "strategies"
VIOLATIONS_FILE = Path(__file__).parent / "_known_violations.json"

# The entry point of the per-step path. Everything the base strategy calls from
# here, transitively, IS the training loop.
STEP_ENTRY_POINT = "train_step"
# They hand the step engine its inputs and loss terms; their closures run in the step.
TERMS_HOOKS = (*STEP_HOOKS[1:], *STEP_PARTS)


_BASE_SUPPORT = "base_support"


def _self_calls(fn: ast.AST) -> set[str]:
    return {
        n.func.attr
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "self"
    }


def _bound_member(value: ast.expr) -> tuple[str, str] | None:
    """``(module alias, function)`` for ``mod.fn``, ``staticmethod(mod.fn)`` or ``classmethod(mod.fn)``."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("staticmethod", "classmethod")
        and len(value.args) == 1
    ):
        value = value.args[0]
    if (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and not value.attr.startswith("__")
    ):
        return value.value.id, value.attr
    return None


def _composed_call_graph(root: Path) -> dict[str, set[str]]:
    """``{method: self.X callees}`` for ``BaseTrainingStrategy`` as it is composed at import.

    Since split 4e the class body binds per-step methods out of ``base_support/``
    (``_compute_losses = _loss_orchestration._compute_losses``) and inherits others from
    ``base_support/training_step_strategy.py``; a walk of ``base.py`` alone saw ``train_step``
    call a name nothing defined there and stopped at one method. Follow the bindings and
    the base_support classes so the graph is the one the running class has.
    """
    support = root / _BASE_SUPPORT
    base_tree = parse_file(root / "base.py")
    mod_of: dict[str, str] = {}  # import alias -> base_support module stem
    for node in ast.walk(base_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.endswith(_BASE_SUPPORT):
                for a in node.names:
                    mod_of[a.asname or a.name] = a.name
            elif f".{_BASE_SUPPORT}." in f".{node.module}.":
                for a in node.names:
                    mod_of[a.asname or a.name] = node.module.rsplit(".", 1)[1]
    funcs: dict[str, dict[str, set[str]]] = {}

    def module_funcs(stem: str) -> dict[str, set[str]]:
        if stem not in funcs:
            path = support / f"{stem}.py"
            funcs[stem] = {}
            if path.is_file():
                for n in parse_file(path).body:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        funcs[stem][n.name] = _self_calls(n)
        return funcs[stem]

    defined: dict[str, set[str]] = {}

    def add(name: str, callees: set[str]) -> None:
        defined.setdefault(name, set()).update(callees)

    for cls in (n for n in base_tree.body if isinstance(n, ast.ClassDef)):
        for m in cls.body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(m.name, _self_calls(m))
            elif isinstance(m, ast.Assign) and len(m.targets) == 1:
                bound = _bound_member(m.value)
                target = m.targets[0]
                if bound and isinstance(target, ast.Name) and bound[0] in mod_of:
                    fn = module_funcs(mod_of[bound[0]]).get(bound[1])
                    if fn is not None:
                        add(target.id, fn)
    inherited = support / "training_step_strategy.py"
    if inherited.is_file():
        for cls in (
            n
            for n in parse_file(inherited).body
            if isinstance(n, ast.ClassDef)
        ):
            for m in cls.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(m.name, _self_calls(m))
    return defined


def _derive_target_methods() -> frozenset[str]:
    """Methods on the per-step path, read off ``base.py``'s own call graph.

    This set used to be enumerated: ``{training_step, train_step,
    optimizer_step, compute_loss}``. Three of those four names were defined
    ZERO times anywhere under ``strategies/`` -- the audit was of a vocabulary,
    not of the code -- while the real per-step hook ``_compute_losses_impl``
    (144 definers, versus ``train_step``'s 16) was never looked at. A gate that
    covers ~10% of its own subject is the shape non-negotiable #15 exists to
    stop, and no amount of running it green would have revealed that.

    So derive instead: start at ``train_step`` on the base strategy and walk
    ``self.X(...)`` transitively through the methods ``base.py`` itself defines.
    Anything reachable runs once per step by construction, and a new hook added
    to the template is audited the day it is added rather than the day someone
    remembers to extend a literal.

    ``validation_step`` is deliberately NOT a root: it is not defined in
    ``base.py``, and the rule this enforces is about the *training* loop. Adding
    it is a separate decision with a much larger allow-list, not a free widening.
    """
    defined = _composed_call_graph(STRATEGIES_ROOT)
    if STEP_ENTRY_POINT not in defined:
        # Absent is a state to REPORT, never one to infer (non-negotiable #18).
        # Silently returning {} here would make every violation vanish and the
        # gate print green -- the exact failure this rewrite exists to remove.
        raise RuntimeError(
            f"{STEP_ENTRY_POINT!r} is not defined in {STRATEGIES_ROOT / 'base.py'}. "
            "The per-step entry point was renamed; update STEP_ENTRY_POINT rather "
            "than letting the audited set silently empty out."
        )
    reached = {STEP_ENTRY_POINT}
    frontier = [STEP_ENTRY_POINT]
    while frontier:
        for callee in defined.get(frontier.pop(), ()):
            if callee in defined and callee not in reached:
                reached.add(callee)
                frontier.append(callee)
    return frozenset(reached)


# Methods whose bodies are audited
TARGET_METHODS: frozenset[str] = _derive_target_methods()

# Banned attribute names (accessed as method calls, e.g. tensor.item())
BANNED_ATTRS: frozenset[str] = frozenset({"item", "cpu", "tolist", "numpy"})

# Calls whose result forces a device->host transfer the moment it is used as a
# Python truth value -- ``D12#5``.  ``.any()``/``.all()`` return a 0-dim tensor
# and the predicates return a bool tensor; either one in an ``if`` test makes
# the branch wait on the GPU.  ``_BannedCallFinder`` cannot see these: no
# ``.item()`` is written anywhere.
IMPLICIT_SYNC_ATTRS: frozenset[str] = frozenset({"any", "all", "isnan", "isinf", "isfinite"})

# The same predicates reached as bare names (``from torch import isnan``).
# ``any``/``all`` are deliberately NOT here: as a bare name they are the Python
# builtins over a generator, which never touch a tensor.  Three sites in the
# audited methods rely on that distinction -- ``all(k in params for k in ...)``
# in ``cycle_bloch_digital_twin_strategy`` (twice) and an ``any(isinstance(...))``
# in ``domain_adaptation`` -- and flagging them would be a loud wrong answer.
IMPLICIT_SYNC_NAMES: frozenset[str] = frozenset({"isnan", "isinf", "isfinite"})

# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _forced_sync_in_test(test: ast.expr) -> str | None:
    """Name the call that forces ``test`` to a Python bool, or ``None``.

    Returns at most **one** label per ``if``, deliberately.
    ``torch.isnan(x).any() or torch.isinf(x).any()`` is one branch and one sync
    point; its four matching calls counted separately would inflate the debt
    report from 4 sites to 7.  ``ast.walk`` is breadth-first, so the first hit
    is the outermost forcing call -- ``any()`` for that expression, ``isfinite``
    for ``not torch.isfinite(total)`` -- which is the one actually booled.
    """
    for node in ast.walk(test):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr in IMPLICIT_SYNC_ATTRS:
            return f"if {node.func.attr}()"
        if isinstance(node.func, ast.Name) and node.func.id in IMPLICIT_SYNC_NAMES:
            return f"if {node.func.id}()"
    return None


def _deferred_callables(method: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[int]:
    """``id``s of the lambdas and nested defs in ``method`` whose bodies the method does not run.

    A call written in a callable's body runs when the callable is called, not
    where it is written. The rule, failing closed:

    * a ``lambda`` is deferred only when it is a value of a dict literal (a table
      of thunks resolved later, e.g. a snapshot ``extra={"k": lambda: ...}``);
      called in place, passed to any call, bound to a name or anything else, it
      counts;
    * a nested ``def`` is deferred only when its name is never loaded in the
      method outside its own body; called or passed anywhere, it counts.

    Each body is still scanned once, where it is written, so a helper called
    twice reports its sites once. Defaults and decorators are evaluated at
    definition time and are always scanned.
    """
    parents = {c: p for p in ast.walk(method) for c in ast.iter_child_nodes(p)}
    deferred: set[int] = set()
    for node in ast.walk(method):
        if node is method:
            continue
        if isinstance(node, ast.Lambda):
            parent = parents[node]
            if isinstance(parent, ast.Dict) and any(v is node for v in parent.values):
                deferred.add(id(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            own = {id(n) for n in ast.walk(node)}
            loaded = any(
                isinstance(n, ast.Name)
                and n.id == node.name
                and isinstance(n.ctx, ast.Load)
                and id(n) not in own
                for n in ast.walk(method)
            )
            if not loaded:
                deferred.add(id(node))
    return frozenset(deferred)


class _SkipsDeferredBodies(ast.NodeVisitor):
    """Visit a method without descending into the bodies it does not run."""

    def __init__(self, deferred: frozenset[int] = frozenset()) -> None:
        self.deferred = deferred
        self.found: list[tuple[str, int]] = []

    def _visit_callable(self, node: ast.Lambda | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if id(node) not in self.deferred:
            self.generic_visit(node)
            return
        for d in getattr(node, "decorator_list", []):
            self.visit(d)
        for d in [*node.args.defaults, *node.args.kw_defaults]:
            if d is not None:
                self.visit(d)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_callable(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_callable(node)


class _ImplicitSyncFinder(_SkipsDeferredBodies):
    """Collect (label, lineno) for ``if`` tests that force a tensor to bool.

    Scoped to ``ast.If`` as the row specifies.  ``while`` and ``assert`` sync
    the same way but are a separate decision with a separate blast radius, and
    an ``x if c else y`` ternary is ``ast.IfExp`` -- none are widened into here
    without their own measurement.  Each ``elif`` is its own ``ast.If`` and so
    is reported separately, which is correct: each is a distinct branch.
    """

    def visit_If(self, node: ast.If) -> None:
        label = _forced_sync_in_test(node.test)
        if label is not None:
            self.found.append((label, node.lineno))
        self.generic_visit(node)


def _empty_cache_names(tree: ast.Module) -> frozenset[str]:
    """Bare names ``empty_cache`` is reachable under, wherever it is imported."""
    return frozenset(
        {"empty_cache"}
        | {
            a.asname
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom)
            for a in n.names
            if a.name == "empty_cache" and a.asname
        }
    )


class _BannedCallFinder(_SkipsDeferredBodies):
    """Collect (attr_name, lineno) for banned calls inside a node."""

    def __init__(
        self, deferred: frozenset[int] = frozenset(), empty_cache: frozenset[str] = frozenset()
    ) -> None:
        super().__init__(deferred)
        self.empty_cache = empty_cache

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        name = None
        if isinstance(f, ast.Attribute):  # tensor.item(), torch.cuda.empty_cache()
            name = f.attr
        elif isinstance(f, ast.Name) and f.id in self.empty_cache:
            name = "empty_cache"
        elif (  # getattr(tensor, "item")()
            isinstance(f, ast.Call)
            and isinstance(f.func, ast.Name)
            and f.func.id == "getattr"
            and len(f.args) > 1
            and isinstance(f.args[1], ast.Constant)
        ):
            name = f.args[1].value
        if name in BANNED_ATTRS:
            self.found.append((f"{name}()", node.lineno))
        elif name == "empty_cache":
            self.found.append(("torch.cuda.empty_cache()", node.lineno))
        self.generic_visit(node)


_DIFFUSION_PKG = "spectramr.infrastructure.training.strategies.diffusion"


def _package_imports(tree: ast.Module) -> dict[str, str]:
    """``{bound name: module stem}`` for ``from <diffusion package>.<stem> import name``."""
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            prefix, _, stem = node.module.rpartition(".")
            if prefix == _DIFFUSION_PKG:
                for alias in node.names:
                    bound[alias.asname or alias.name] = stem
    return bound


def _derive_loss_stage_modules(root: Path) -> frozenset[Path]:
    """Modules the diffusion loss pass was split into, read off the delegation.

    ``DiffusionTrainingStrategy._compute_losses_impl`` is a one-line
    ``Collaborator(self).run(...)``; its body lives in the collaborator's module
    and in the stage modules that module imports from the package. Scanning by
    method name alone lost those sites when the body moved (the three baselined
    ``.item()``s), so every function of these modules is audited. One level
    deep on purpose: helpers the stages call were never part of the old body.
    """
    strategy = root / "diffusion" / "strategy.py"
    if not strategy.is_file():
        return frozenset()  # a planted tree without the package has no delegation
    tree = parse_file(strategy)
    imports = _package_imports(tree)
    collaborators: set[str] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "_compute_losses_impl":
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                f = call.func
                if isinstance(f, ast.Attribute) and f.attr == "run":
                    f = f.value.func if isinstance(f.value, ast.Call) else f
                if isinstance(f, ast.Name) and f.id in imports:
                    collaborators.add(imports[f.id])
    if not collaborators:
        raise RuntimeError(
            f"_compute_losses_impl in {strategy} delegates to no module of {_DIFFUSION_PKG}. "
            "The delegation shape changed; update _derive_loss_stage_modules rather than "
            "letting the audited set silently empty out."
        )
    stems = set(collaborators)
    for stem in collaborators:
        stems |= set(
            _package_imports(
                parse_file(root / "diffusion" / f"{stem}.py")
            ).values()
        )
    return frozenset(root / "diffusion" / f"{stem}.py" for stem in stems)


def _functions_outermost(tree: ast.AST):
    """Every def not nested in another def (nested bodies are visited with their parent)."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from _functions_outermost(node)


_CONSTRUCTORS = frozenset({"__init__", "__post_init__"})
_CALLABLES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _engine_modules(root: Path) -> frozenset[Path]:
    return frozenset(src_files(root / "engine")) if (root / "engine").is_dir() else frozenset()


def _engine_scopes(tree: ast.Module):
    """``(name, nodes, deferred)`` for every body of an engine module that a step can run."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Lambda):
            yield "<lambda>", [node.body], frozenset()
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(reversed(list(ast.iter_child_nodes(node))))
        elif node.name in _CONSTRUCTORS:
            later = [n for n in ast.walk(node) if n is not node and isinstance(n, _CALLABLES)]
            inner = {id(c) for n in later for c in ast.walk(n) if c is not n}
            for n in (n for n in later if id(n) not in inner):
                yield node.name, [n.body] if isinstance(n, ast.Lambda) else n.body, frozenset()
        else:
            yield node.name, node.body, _deferred_callables(node)


def _term_functions(tree: ast.Module) -> list:
    """The term hooks of each class plus the same-module functions they call or pass on."""
    functions = qualified_functions(tree)
    roots = [n for n in functions if n.rpartition(".")[2] in TERMS_HOOKS]
    reached = _helper_closure(functions, roots, frozenset(), references=True)
    return [functions[n] for n in reached]


def _method_scopes(candidates: list):
    for node in candidates:
        yield node.name, node.body, _deferred_callables(node)


def _scan_violations(root: Path | None = None) -> list[dict[str, str | int]]:
    """Return all training-loop discipline violations found via AST.

    ``root`` overrides the strategies directory so a violation can be planted on
    a throwaway tree and the gate watched going red (non-negotiable #15).
    """
    root = STRATEGIES_ROOT if root is None else root
    violations: list[dict[str, str | int]] = []
    stage_modules = _derive_loss_stage_modules(root)
    engine_modules = _engine_modules(root)
    for py_file in src_files(root):
        try:
            # Real tree: keep the src-relative key the allow-list is written in.
            rel = str(py_file.relative_to(REPO_ROOT / "src"))
        except ValueError:  # a planted tree lives outside the repo
            rel = str(py_file.relative_to(root))
        try:
            tree = parse_file(py_file)
        except (OSError, SyntaxError):
            continue
        if py_file in engine_modules:
            scopes = _engine_scopes(tree)
        elif py_file in stage_modules:
            scopes = _method_scopes(list(_functions_outermost(tree)))
        else:
            named = [
                n
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name in TARGET_METHODS
            ]
            scopes = _method_scopes(list(dict.fromkeys([*named, *_term_functions(tree)])))
        aliases = _empty_cache_names(tree)
        for name, body, deferred in scopes:
            finder = _BannedCallFinder(deferred, aliases)
            implicit = _ImplicitSyncFinder(deferred)
            # Visit only the *body* of the method (not nested class defs)
            for child in body:
                finder.visit(child)
                implicit.visit(child)
            for call, lineno in finder.found + implicit.found:
                violations.append({"file": rel, "method": name, "call": call, "line": lineno})
    return violations


# ---------------------------------------------------------------------------
# Allowlist helpers
# ---------------------------------------------------------------------------


def _load_known() -> list[dict]:
    if not VIOLATIONS_FILE.exists():
        return []
    data = json.loads(VIOLATIONS_FILE.read_text())
    return data.get("training_loop", [])


def _vkey(v: dict) -> tuple[str, str, str]:
    # (file, method, call) — line numbers shift, so we don't include them
    return (v["file"], v["method"], v["call"])


def _allowance(v: dict) -> int:
    """How many occurrences this entry forgives. Absent ``count`` means one."""
    return int(v.get("count", 1))


def _new_only(found: list[dict], known: list[dict]) -> list[dict]:
    """Violations beyond what the allow-list records.

    Keyed on identity AND COUNT. Identity alone leaves the hole non-negotiable
    #20 names for the LOC ratchet: growth inside an already-recorded entry is
    invisible, so a second ``.item()`` added to a method that already has one
    lands green forever. The allow-list forgives the occurrences it recorded,
    not the method.
    """
    budget: dict[tuple[str, str, str], int] = {}
    for k in known:
        budget[_vkey(k)] = budget.get(_vkey(k), 0) + _allowance(k)
    new: list[dict] = []
    for v in sorted(found, key=lambda x: (x["file"], x["method"], x["line"])):
        if budget.get(_vkey(v), 0) > 0:
            budget[_vkey(v)] -= 1
        else:
            new.append(v)
    return new


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_no_new_training_loop_gpu_sync_calls() -> None:
    """Gate: fail if a NEW GPU-sync call appears in a training-step method.

    Pre-existing violations are tracked in
    ``tests/architecture/_known_violations.json["training_loop"]``.

    Allowed exception: calls in helper methods that are NOT themselves named
    ``train_step`` / ``training_step`` / ``optimizer_step`` / ``compute_loss``
    are not checked here.  Move metric-extraction logic to a ``_metrics()``
    helper to keep the hot path clean.
    """
    found = _scan_violations()
    known = _load_known()
    new = _new_only(found, known)
    if new:
        lines = [
            "NEW GPU-sync calls in training-step methods "
            '(not in _known_violations.json["training_loop"]):'
        ]
        for v in new:
            lines.append(f"  {v['file']}::{v['method']}:{v['line']}  ->  {v['call']}")
        lines.append(
            "\nFix: extract scalar logging into a post-step helper that runs "
            "outside the hot path.  See CLAUDE.md training-loop rules."
        )
        pytest.fail("\n".join(lines))


@pytest.mark.architecture
def test_training_loop_allowlist_has_no_stale_entries() -> None:
    """Hard gate: every recorded exemption must still describe a real sync call.

    A stale entry makes the allowlist lie about the codebase and silently
    re-exempts the method if a ``.item()`` reappears there. Actionable today, so
    unlike the debt report below this stays a hard failure (#629).
    """
    found = {_vkey(v) for v in _scan_violations()}
    stale = [v for v in _load_known() if _vkey(v) not in found]
    assert not stale, (
        f"{len(stale)} stale training_loop entries in _known_violations.json "
        "(sync call no longer present — remove them):\n"
        + "\n".join(f"  {v['file']}::{v['method']}  {v['call']}" for v in stale)
    )


@pytest.mark.architecture
@pytest.mark.slow
@pytest.mark.debt_tracker
@pytest.mark.xfail(
    strict=False,
    reason="Debt report: red until every recorded GPU-sync call is out of the hot "
    "path. XPASS means the debt is paid — delete this marker.",
)
def test_no_known_training_loop_violations_remain() -> None:
    """Debt report: how many recorded GPU-sync violations are left.

    Run ``pytest -m debt_tracker -rx`` to read them.
    """
    found = _scan_violations()
    known = _load_known()
    still_present = [v for v in known if any(_vkey(v) == _vkey(f) for f in found)]
    if still_present:
        msg = (
            f"{len(still_present)} known training-loop violations still present "
            "(remove from _known_violations.json once fixed):\n"
            + "\n".join(f"  {v['file']}::{v['method']}  {v['call']}" for v in still_present)
        )
        pytest.fail(msg)


# ---------------------------------------------------------------------------
# Planted violations (non-negotiable #15)
# ---------------------------------------------------------------------------
#
# Until 2026-08 this detector had none, and that is precisely how it stayed
# green for months while auditing three method names that were defined nowhere.
# Every rule below is watched FAILING on a tree built for the purpose: one plant
# per banned call, one per shape the derivation is supposed to have unlocked,
# and one negative per way the gate could go loud-wrong.


# Assembled rather than written literally. ``tests/conftest.py`` auto-marks a
# test ``gpu`` when the pattern ``torch.cuda.empty_cache`` appears anywhere in
# its source OR its enclosing CLASS's source, and the CPU lane then skips it.
# Spelling the banned call out here would silently disable every plant in the
# class below — a detector test for a CUDA rule cannot contain the CUDA rule.
_EMPTY_CACHE = "torch.cuda." + "empty_cache()"


def _plant_strategy(tmp_path: Path, body: str, name: str = "planted_strategy.py") -> Path:
    """Write a throwaway strategy module and return the root to scan."""
    (tmp_path / name).write_text(body, encoding="utf-8")
    return tmp_path


class TestDetectorFiresOnPlantedViolations:
    """A gate nobody has watched fail is not a gate."""

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("call", "line"),
        [
            ("item()", "        x = loss.item()"),
            ("cpu()", "        x = loss.cpu()"),
            ("tolist()", "        x = loss.tolist()"),
            ("numpy()", "        x = loss.numpy()"),
            (_EMPTY_CACHE, f"        {_EMPTY_CACHE}"),
        ],
    )
    def test_each_banned_call_is_caught(self, tmp_path, call, line) -> None:
        root = _plant_strategy(tmp_path, f"class S:\n    def train_step(self):\n{line}\n")
        found = _scan_violations(root)
        assert [v["call"] for v in found] == [call]

    @pytest.mark.architecture
    def test_the_real_per_step_hook_is_audited(self, tmp_path) -> None:
        """The regression pin for the whole rewrite.

        ``_compute_losses_impl`` is defined in **134 files** (145 definitions)
        under ``strategies/`` -- re-measured 2026-08-23 -- and was
        invisible to the enumerated set. If ``TARGET_METHODS`` ever reverts to a
        literal that omits it, this plant goes green and the test fails.
        """
        root = _plant_strategy(
            tmp_path,
            "class S:\n    def _compute_losses_impl(self):\n        return loss.item()\n",
        )
        found = _scan_violations(root)
        assert len(found) == 1, "the real per-step hook is not being audited"
        assert found[0]["method"] == "_compute_losses_impl"

    @pytest.mark.architecture
    def test_a_method_off_the_per_step_path_is_not_audited(self, tmp_path) -> None:
        """Negative control: setup code may sync freely, and must not be flagged.

        Without this, "audit everything" would pass every positive plant above
        while making the gate useless.
        """
        root = _plant_strategy(
            tmp_path,
            "class S:\n"
            "    def _setup_strategy_specific_components(self):\n"
            "        return cfg.item()\n",
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_docstring_mention_is_not_a_call(self, tmp_path) -> None:
        root = _plant_strategy(
            tmp_path,
            'class S:\n    def train_step(self):\n        """Never call .item() here."""\n',
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_a_second_occurrence_in_a_recorded_method_is_new(self) -> None:
        """The NN20 hole: identity alone forgives a method, not an occurrence.

        One recorded ``.item()`` must not pre-forgive the next one added beside
        it. Without the count, this is the shape that lands green forever.
        """
        known = [{"file": "f.py", "method": "train_step", "call": "item()", "count": 1}]
        twice = [
            {"file": "f.py", "method": "train_step", "call": "item()", "line": 10},
            {"file": "f.py", "method": "train_step", "call": "item()", "line": 11},
        ]
        assert len(_new_only(twice, known)) == 1
        assert _new_only(twice[:1], known) == []

    @pytest.mark.architecture
    def test_entry_without_count_still_forgives_one(self) -> None:
        """Back-compat: the schema predates ``count`` and older entries omit it."""
        known = [{"file": "f.py", "method": "train_step", "call": "item()"}]
        one = [{"file": "f.py", "method": "train_step", "call": "item()", "line": 10}]
        assert _new_only(one, known) == []


class TestTheImplicitSyncVisitorFiresOnPlantedViolations:
    """``D12#5``: the syncs that no ``.item()`` spelling makes visible.

    Every rule the visitor claims is watched failing here, and every shape that
    rule can take -- attribute ``.any()``/``.all()``, the ``torch.isnan``
    predicate family, the ``or``-chained pair, and ``elif``. The negatives
    matter as much: this visitor's one way to be loud-wrong is to flag the
    Python builtins, and three real sites in the audited methods would break.
    """

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("expected", "test_src"),
        [
            ("if any()", "flags.any()"),
            ("if all()", "flags.all()"),
            ("if isnan()", "torch.isnan(x)"),
            ("if isinf()", "torch.isinf(x)"),
            ("if isfinite()", "not torch.isfinite(x)"),
            # The bare-name predicate form (``from torch import isnan``). No
            # strategy writes it today; it is matched so that adding the import
            # cannot quietly reopen the hole.
            ("if isnan()", "isnan(x)"),
        ],
    )
    def test_each_truth_forcing_call_is_caught(self, tmp_path, expected, test_src) -> None:
        root = _plant_strategy(
            tmp_path,
            f"class S:\n    def _compute_losses_impl(self):\n        if {test_src}:\n            pass\n",
        )
        found = _scan_violations(root)
        assert [v["call"] for v in found] == [expected]

    @pytest.mark.architecture
    def test_one_violation_per_if_not_per_matching_call(self, tmp_path) -> None:
        """The real ``graph_cold_diffusion_strategy`` shape, in miniature.

        ``torch.isnan(p).any() or torch.isinf(p).any()`` matches four times and
        is **one** branch and one sync point. Counting calls would have made the
        debt report read 7 sites where the tree has 4 -- a detector that
        overstates is as untrustworthy as one that misses.
        """
        root = _plant_strategy(
            tmp_path,
            "class S:\n    def _compute_losses_impl(self):\n"
            "        if torch.isnan(p).any() or torch.isinf(p).any():\n            pass\n",
        )
        found = _scan_violations(root)
        assert len(found) == 1, f"expected one violation per if-test, got {found}"
        assert found[0]["call"] == "if any()"

    @pytest.mark.architecture
    def test_each_elif_is_its_own_branch(self, tmp_path) -> None:
        """An ``elif`` is a separate ``ast.If`` and a separate sync -- both count."""
        root = _plant_strategy(
            tmp_path,
            "class S:\n    def _compute_losses_impl(self):\n"
            "        if a.any():\n            pass\n"
            "        elif b.all():\n            pass\n",
        )
        found = _scan_violations(root)
        assert [v["call"] for v in found] == ["if any()", "if all()"]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "test_src",
        [
            # The Python builtins over a generator: no tensor is touched.
            # ``cycle_bloch_digital_twin_strategy`` has two of these and
            # ``domain_adaptation`` one; flagging them is the loud-wrong answer.
            "all(k in params for k in ('M0', 'T1', 'T2'))",
            "any(isinstance(v, dict) for v in batch.values())",
        ],
    )
    def test_the_builtin_over_a_generator_is_not_a_sync(self, tmp_path, test_src) -> None:
        root = _plant_strategy(
            tmp_path,
            f"class S:\n    def _compute_losses_impl(self):\n        if {test_src}:\n            pass\n",
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "src",
        [
            # Outside an ``if`` test: assigning the result syncs nothing until
            # something booleans it, and the row scopes the rule to ``ast.If``.
            "        bad = flags.any()\n",
            # ``while`` and the ``IfExp`` ternary sync the same way but are a
            # separate decision with their own blast radius -- not widened into
            # here without their own measurement.
            "        while flags.any():\n            break\n",
            "        y = 1 if flags.any() else 2\n",
        ],
    )
    def test_the_rule_does_not_reach_past_its_scope(self, tmp_path, src) -> None:
        root = _plant_strategy(tmp_path, f"class S:\n    def _compute_losses_impl(self):\n{src}")
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_a_method_off_the_per_step_path_is_not_audited(self, tmp_path) -> None:
        """Negative control: setup code may boolean a tensor freely."""
        root = _plant_strategy(
            tmp_path,
            "class S:\n    def build_dataset(self):\n        if flags.any():\n            pass\n",
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_removing_the_visitor_makes_the_plant_go_uncaught(self, tmp_path, monkeypatch) -> None:
        """Mutation: prove the plants above are caught by *this* visitor.

        Without this, a plant that some other rule happens to catch reads as
        evidence for a visitor that could be doing nothing.
        """
        monkeypatch.setattr(sys.modules[__name__], "IMPLICIT_SYNC_ATTRS", frozenset(), raising=True)
        monkeypatch.setattr(sys.modules[__name__], "IMPLICIT_SYNC_NAMES", frozenset(), raising=True)
        root = _plant_strategy(
            tmp_path,
            "class S:\n    def _compute_losses_impl(self):\n        if flags.any():\n            pass\n",
        )
        assert _scan_violations(root) == [], "the plant is being caught by some other rule"


class TestCallableBodiesCountOnlyWhenRun:
    """A lambda or nested def's body is attributed to the method only if the method runs it.

    The false positive this pins: ``diffusion._compute_losses_impl`` hands the
    snapshot writer ``extra={"timesteps": lambda: timesteps...tolist()}``. The
    thunk ran zero times per training step and once when the writer resolved it,
    yet the gate reported the ``tolist()`` as a new per-step sync.
    """

    @staticmethod
    def _calls(tmp_path: Path, body: str) -> list[str]:
        src = "class S:\n    def _compute_losses_impl(self, x, xs):\n" + body
        return [v["call"] for v in _scan_violations(_plant_strategy(tmp_path, src))]

    @pytest.mark.architecture
    def test_a_thunk_in_a_dict_literal_is_deferred(self, tmp_path) -> None:
        body = '        self.save(extra={"t": lambda: x.tolist()})\n'
        assert self._calls(tmp_path, body) == []

    @pytest.mark.architecture
    def test_the_same_thunk_passed_directly_is_counted(self, tmp_path) -> None:
        """Pairs the green plant above: only the dict-value position defers."""
        body = "        self.save(extra=lambda: x.tolist())\n"
        assert self._calls(tmp_path, body) == ["tolist()"]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "body",
        [
            "        y = (lambda: x.item())()\n",
            "        y = list(map(lambda t: t.item(), xs))\n",
            "        y = sorted(xs, key=lambda t: t.item())\n",
            # An unknown callee may call it per step: fail closed.
            "        self.run(cb=lambda: x.item())\n",
            "        f = lambda: x.item()\n        y = f()\n",
        ],
    )
    def test_a_lambda_that_runs_is_counted(self, tmp_path, body) -> None:
        assert len(self._calls(tmp_path, body)) == 1

    @pytest.mark.architecture
    def test_a_nested_def_called_per_step_is_counted(self, tmp_path) -> None:
        body = "        def _h(t):\n            return t.tolist()\n        y = _h(x)\n"
        assert self._calls(tmp_path, body) == ["tolist()"]

    @pytest.mark.architecture
    def test_a_nested_def_passed_to_a_call_is_counted(self, tmp_path) -> None:
        body = "        def _h(t):\n            return t.item()\n        y = list(map(_h, xs))\n"
        assert self._calls(tmp_path, body) == ["item()"]

    @pytest.mark.architecture
    def test_a_nested_def_called_twice_reports_its_sites_once(self, tmp_path) -> None:
        """The ``diffusion._stat`` shape: its 3 baselined ``item()`` must not read as 6."""
        body = "        def _h(t):\n            return t.item()\n        a = _h(x)\n        b = _h(x)\n"
        assert self._calls(tmp_path, body) == ["item()"]

    @pytest.mark.architecture
    def test_a_nested_def_never_referenced_is_deferred(self, tmp_path) -> None:
        body = "        def _h(t):\n            return t.tolist()\n"
        assert self._calls(tmp_path, body) == []

    @pytest.mark.architecture
    def test_an_implicit_sync_in_a_deferred_body_is_deferred(self, tmp_path) -> None:
        body = "        def _h(t):\n            if t.any():\n                pass\n"
        assert self._calls(tmp_path, body) == []
        assert self._calls(tmp_path, body + "        _h(x)\n") == ["if any()"]

    @pytest.mark.architecture
    def test_a_default_argument_runs_at_definition(self, tmp_path) -> None:
        body = '        self.save(extra={"t": lambda n=x.item(): n})\n'
        assert self._calls(tmp_path, body) == ["item()"]

    @pytest.mark.architecture
    def test_a_real_call_in_the_method_body_is_counted(self, tmp_path) -> None:
        body = '        self.save(extra={"t": lambda: x.tolist()})\n        y = x.tolist()\n'
        assert self._calls(tmp_path, body) == ["tolist()"]

    @pytest.mark.architecture
    def test_disabling_the_deferral_makes_the_thunk_red(self, tmp_path, monkeypatch) -> None:
        """Mutation: the dict-value plant is green because of the rule, not a blind walk."""
        monkeypatch.setattr(
            sys.modules[__name__], "_deferred_callables", lambda _m: frozenset(), raising=True
        )
        body = '        self.save(extra={"t": lambda: x.tolist()})\n'
        assert self._calls(tmp_path, body) == ["tolist()"]


def _plant_engine(tmp_path: Path, body: str, module: str = "parts.py") -> list[tuple[str, str]]:
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / module).write_text(body, encoding="utf-8")
    return [(v["method"], v["call"]) for v in _scan_violations(tmp_path)]


def _part(method: str, body: str) -> str:
    return f"class Part:\n    def {method}(self, x, xs):\n{body}"


class TestTheStepEngineIsAudited:
    """The composed engine runs every step under names the base call graph never reaches."""

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "method",
        ["prepare", "predict", "adapt", "report", "compute", "run", "__call__", "_add_terms"],
    )
    def test_each_step_method_is_audited(self, tmp_path, method) -> None:
        body = _part(method, "        return x.item()\n")
        assert _plant_engine(tmp_path, body) == [(method, "item()")]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("expected", "statement"),
        [
            ("item()", "x.item()"),
            ("cpu()", "x.cpu()"),
            ("tolist()", "x.tolist()"),
            ("numpy()", "x.numpy()"),
            (_EMPTY_CACHE, _EMPTY_CACHE),
            ("item()", "[t.item() for t in xs]"),
            ("cpu()", "{k: v.cpu() for k, v in xs.items()}"),
            ("item()", "sum(t.item() for t in xs)"),
            ("item()", "(lambda: x.item())()"),
            ("item()", 'self.log(f"{x.item():.6f}")'),
            ("item()", 'getattr(x, "item")()'),
            ("cpu()", 'getattr(x, "cpu")()'),
        ],
    )
    def test_each_shape_is_caught(self, tmp_path, expected, statement) -> None:
        body = _part("predict", f"        {statement}\n")
        assert _plant_engine(tmp_path, body) == [("predict", expected)]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "source",
        [
            "from torch.cuda import empty_cache\ndef run(x):\n    empty_cache()\n",
            "from torch.cuda import empty_cache as ec\ndef run(x):\n    ec()\n",
            "def run(x):\n    from torch.cuda import empty_cache as ec\n    ec()\n",
            "import torch.cuda as tc\ndef run(x):\n    tc.empty_cache()\n",
        ],
    )
    def test_an_imported_or_aliased_empty_cache_is_caught(self, tmp_path, source) -> None:
        assert _plant_engine(tmp_path, source) == [("run", _EMPTY_CACHE)]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("def helper(t):\n    return t.item()\n", ("helper", "item()")),
            (_part("adapt", "        if x.any():\n            pass\n"), ("adapt", "if any()")),
            (
                _part("predict", "        def h():\n            return x.cpu()\n        h()\n"),
                ("predict", "cpu()"),
            ),
            (
                "class P:\n    def __init__(self):\n        self.f = lambda t: t.item()\n",
                ("__init__", "item()"),
            ),
            (
                "class P:\n    def __init__(self):\n        def f(t):\n            return t.cpu()\n"
                "        self.f = f\n",
                ("__init__", "cpu()"),
            ),
            ("class P:\n    f = lambda self, t: t.item()\n", ("<lambda>", "item()")),
            (
                "try:\n    pass\nexcept ImportError:\n    def run(x):\n        x.item()\n",
                ("run", "item()"),
            ),
        ],
    )
    def test_helpers_and_deferred_homes_are_caught(self, tmp_path, source, expected) -> None:
        assert _plant_engine(tmp_path, source) == [expected]

    @pytest.mark.architecture
    def test_a_new_engine_module_is_audited(self, tmp_path) -> None:
        body = _part("compute", "        return x.item()\n")
        assert _plant_engine(tmp_path, body, "later_parts.py") == [("compute", "item()")]

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        "source",
        [
            _part("predict", "        return x.detach().mean()\n"),
            _part("report", '        """Never call .item() here."""\n'),
            _part("adapt", '        self.save(extra={"t": lambda: x.tolist()})\n'),
            _part("run", '        return getattr(x, "shape")\n'),
            "class P:\n    def __init__(self, cfg):\n        self.w = cfg.item()\n",
        ],
    )
    def test_compliant_engine_code_stays_green(self, tmp_path, source) -> None:
        assert _plant_engine(tmp_path, source) == []

    @pytest.mark.architecture
    def test_the_real_engine_is_scanned_and_holds_one_recorded_sync(self) -> None:
        stems = {p.stem for p in _engine_modules(STRATEGIES_ROOT)}
        assert {"engine", "reconstruction_parts"} <= stems
        found = [v for v in _scan_violations() if "strategies/engine/" in v["file"]]
        assert [(v["method"], v["call"]) for v in found] == [("__call__", "item()")]


_PLANT_STRATEGY = (
    "from spectramr.infrastructure.training.strategies.diffusion.losses_pass import Assembler\n"
    "class S:\n"
    "    def _compute_losses_impl(self, x):\n"
    "        return Assembler(self).run(x)\n"
)
_PLANT_PASS = (
    "from spectramr.infrastructure.training.strategies.diffusion.losses_stage import stage\n"
    "class Assembler:\n"
    "    def __init__(self, host):\n"
    "        self.host = host\n"
    "    def run(self, x):\n"
    "        return stage(self.host, x)\n"
)


def _plant_loss_package(tmp_path: Path, **modules: str) -> Path:
    """A throwaway ``diffusion`` package whose loss pass delegates, as the real one does."""
    pkg = tmp_path / "diffusion"
    pkg.mkdir()
    (pkg / "strategy.py").write_text(_PLANT_STRATEGY, encoding="utf-8")
    files = {"losses_pass": _PLANT_PASS, "losses_stage": "def stage(self, x):\n    return x\n"}
    files.update(modules)
    for stem, body in files.items():
        (pkg / f"{stem}.py").write_text(body, encoding="utf-8")
    return tmp_path


class TestTheLossStagesAreAudited:
    """The diffusion loss pass moved out of ``_compute_losses_impl``; the gate follows it."""

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("module", "body", "expected"),
        [
            # A stage function under a name the method-name scan never matches.
            ("losses_stage", "def stage(self, x):\n    return x.item()\n", ["item()"]),
            # The collaborator's own module, including a method and a nested helper.
            (
                "losses_pass",
                _PLANT_PASS + "    def extra(self):\n        return self.t.cpu()\n",
                ["cpu()"],
            ),
            (
                "losses_stage",
                "def stage(self, x):\n    def h(v):\n        return v.numpy()\n    return h(x)\n",
                ["numpy()"],
            ),
            # An implicit sync in a stage-function ``if`` test.
            ("losses_stage", "def stage(self, x):\n    if x.any():\n        pass\n", ["if any()"]),
            # A second function of the stage module, not the first one.
            (
                "losses_stage",
                "def stage(self, x):\n    return x\n\ndef other(self):\n    return t.tolist()\n",
                ["tolist()"],
            ),
        ],
    )
    def test_a_sync_in_a_loss_stage_is_caught(self, tmp_path, module, body, expected) -> None:
        root = _plant_loss_package(tmp_path, **{module: body})
        assert [v["call"] for v in _scan_violations(root)] == expected

    @pytest.mark.architecture
    def test_a_sync_off_the_loss_path_is_not_flagged(self, tmp_path) -> None:
        """Negative control: the package's other modules, and a stage's own helpers."""
        root = _plant_loss_package(
            tmp_path,
            inputs_shape="def prepare(self):\n    return x.item()\n",
            helper="def deep(self):\n    return x.item()\n",
            losses_stage=(
                "from spectramr.infrastructure.training.strategies.diffusion.helper import deep\n"
                "def stage(self, x):\n    return deep(self)\n"
            ),
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_a_compliant_stage_stays_green(self, tmp_path) -> None:
        root = _plant_loss_package(
            tmp_path,
            losses_stage="def stage(self, x):\n    return x.detach().mean()\n",
        )
        assert _scan_violations(root) == []

    @pytest.mark.architecture
    def test_a_delegation_that_resolves_to_nothing_raises(self, tmp_path) -> None:
        root = _plant_loss_package(tmp_path)
        (root / "diffusion" / "strategy.py").write_text(
            "class S:\n    def _compute_losses_impl(self, x):\n        return x\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="delegates to no module"):
            _scan_violations(root)

    @pytest.mark.architecture
    def test_the_real_loss_stages_are_derived(self) -> None:
        stems = {p.stem for p in _derive_loss_stage_modules(STRATEGIES_ROOT)}
        assert {"losses_pass", "losses_forward", "losses_terms", "losses_report"} <= stems

    @pytest.mark.architecture
    def test_the_three_moved_sites_are_still_counted(self) -> None:
        """The recorded count survives the move: same sites, new key, equal total."""
        found = [v for v in _scan_violations() if "strategies/diffusion/" in v["file"]]
        recorded = sum(_allowance(k) for k in _load_known() if "strategies/diffusion/" in k["file"])
        assert len(found) == recorded == 3
        assert {v["file"].rsplit("/", 1)[1] for v in found} == {"losses_terms.py"}


_TERMS = "class S:\n    def _plan_step(self, step):\n        "


class TestTheTermHookIsAudited:
    """Code reachable only through ``_plan_step`` runs in the step."""

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("body", "method"),
        [
            ('return (T("a", lambda x: x.item()),)\n', "_plan_step"),
            ('return (T("a", self._a),)\n    def _a(self, x):\n        return x.item()\n', "_a"),
            (
                'return (T("a", lambda x: self._a(x)),)\n'
                "    def _a(self, x):\n        return self._b(x)\n"
                "    def _b(self, x):\n        return x.item()\n",
                "_b",
            ),
            (
                "p = functools.cache(self._a)\n        return (T('a', p),)\n"
                "    def _a(self, x):\n        return x.item()\n",
                "_a",
            ),
            ('return (T("a", helper),)\ndef helper(x):\n    return x.item()\n', "helper"),
        ],
        ids=["lambda", "method-reference", "through-a-call", "cached", "module-function"],
    )
    def test_a_sync_behind_a_term_is_caught(self, tmp_path, body, method) -> None:
        found = _scan_violations(_plant_strategy(tmp_path, _TERMS + body))
        assert [(v["method"], v["call"]) for v in found] == [(method, "item()")]

    @pytest.mark.architecture
    def test_a_sync_behind_an_inline_term_is_caught(self, tmp_path) -> None:
        source = (
            "class S:\n    def _own_terms(self):\n        part = shared_parts(self._a)\n"
            "        return (T('a', part('a')),)\n    def _a(self, ctx):\n        return ctx.item()\n"
        )
        found = _scan_violations(_plant_strategy(tmp_path, source))
        assert [(v["method"], v["call"]) for v in found] == [("_a", "item()")]

    @pytest.mark.architecture
    def test_a_helper_no_term_reaches_is_not_audited(self, tmp_path) -> None:
        body = "return ()\n    def _setup(self):\n        return cfg.item()\n"
        assert _scan_violations(_plant_strategy(tmp_path, _TERMS + body)) == []

    @pytest.mark.architecture
    @pytest.mark.parametrize(
        ("body", "method"),
        [
            (
                "def term(x):\n            return x.item()\n"
                "        return step, (T('a', term),)\n",
                "_plan_step",
            ),
            (
                "return step, self._more()\n    def _more(self):\n"
                "        return (T('a', lambda x: x.item()),)\n",
                "_more",
            ),
        ],
        ids=["nested-closure", "helper"],
    )
    def test_a_sync_behind_the_step_plan_is_caught(self, tmp_path, body, method) -> None:
        source = "class S:\n    def _plan_step(self, step):\n        " + body
        found = _scan_violations(_plant_strategy(tmp_path, source))
        assert [(v["method"], v["call"]) for v in found] == [(method, "item()")]


class TestTargetMethodDerivation:
    """The audited set is read off the code, not typed into this file."""

    @pytest.mark.architecture
    def test_derivation_reaches_the_documented_hook(self) -> None:
        assert "_compute_losses_impl" in TARGET_METHODS
        assert STEP_ENTRY_POINT in TARGET_METHODS

    @pytest.mark.architecture
    def test_derivation_is_wider_than_the_literal_it_replaced(self) -> None:
        """The three names that were audited while being defined zero times.

        Keeping them would not be harmless -- it is what made the set look
        maintained. They are gone because nothing defines them, and the
        assertion records that rather than trusting it.
        """
        retired = {"training_step", "optimizer_step", "compute_loss"}
        defined = {
            node.name
            for py in src_files(STRATEGIES_ROOT)
            for node in ast.walk(parse_file(py))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert not (retired & defined), (
            "a retired name is defined again — re-run the derivation reasoning"
        )
        assert len(TARGET_METHODS) > 4

    @pytest.mark.architecture
    def test_a_renamed_entry_point_raises_instead_of_emptying(self, tmp_path, monkeypatch) -> None:
        """Absent is a state to REPORT, never one to infer (#18).

        If ``train_step`` is renamed and the derivation silently returns the
        empty set, every violation disappears and the gate prints green — a
        strictly worse failure than the one being fixed.
        """
        (tmp_path / "base.py").write_text(
            "class BaseTrainingStrategy:\n    def step(self):\n        pass\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(sys.modules[__name__], "STRATEGIES_ROOT", tmp_path, raising=True)
        with pytest.raises(RuntimeError, match="not defined in"):
            _derive_target_methods()


_PLANT_BASE = (
    "from pkg.base_support import step as _step\n"
    "\n"
    "class BaseTrainingStrategy(Inherited):\n"
    "    def train_step(self):\n"
    "        self._bound()\n"
    "        self._stat()\n"
    "        self._cls()\n"
    "        self._inherited()\n"
    "    def _local(self):\n"
    "        pass\n"
    "    _bound = _step._bound\n"
    "    _stat = staticmethod(_step._stat)\n"
    "    _cls = classmethod(_step._cls)\n"
)
_PLANT_SUPPORT = {
    "step.py": (
        "def _bound(self):\n    self._local()\n\n"
        "def _stat(self):\n    pass\n\ndef _cls(cls):\n    pass\n\n"
        "def _unbound(self):\n    self._never()\n"
    ),
    "training_step_strategy.py": "class Inherited:\n    def _inherited(self):\n        self._inh_callee()\n",
}


def _plant_composed_tree(tmp_path: Path, *, with_support: bool = True) -> Path:
    (tmp_path / "base.py").write_text(_PLANT_BASE, encoding="utf-8")
    if with_support:
        (tmp_path / "base_support").mkdir(parents=True)
        for rel, body in _PLANT_SUPPORT.items():
            (tmp_path / "base_support" / rel).write_text(body, encoding="utf-8")
    return tmp_path


class TestTheDerivationFollowsTheComposedClass:
    """Split 4e moved the per-step methods out of ``base.py``; the walk must follow them."""

    @pytest.mark.architecture
    def test_the_real_set_reaches_the_methods_that_live_in_base_support(self) -> None:
        for name in (
            "_compute_losses",
            "_compute_losses_impl",
            "_handle_anomalies",
            "_snapshot_views",
        ):
            assert name in TARGET_METHODS

    @pytest.mark.architecture
    def test_bindings_and_inherited_methods_are_followed(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(
            sys.modules[__name__], "STRATEGIES_ROOT", _plant_composed_tree(tmp_path)
        )
        reached = _derive_target_methods()
        assert {"_bound", "_stat", "_cls", "_inherited", "_local"} <= reached
        assert "_never" not in reached  # defined in base_support but never bound into the class

    @pytest.mark.architecture
    def test_not_following_base_support_collapses_the_set(self, tmp_path, monkeypatch) -> None:
        """The pre-fix failure, reproduced: without base_support only the entry point is reached."""
        monkeypatch.setattr(
            sys.modules[__name__],
            "STRATEGIES_ROOT",
            _plant_composed_tree(tmp_path, with_support=False),
        )
        assert _derive_target_methods() == frozenset({"train_step"})

    @pytest.mark.architecture
    def test_a_sync_in_a_base_support_function_is_audited(self, tmp_path) -> None:
        root = tmp_path / "strategies"
        (root / "base_support").mkdir(parents=True)
        (root / "base_support" / "loss_orchestration.py").write_text(
            "def _compute_losses(self):\n    return loss.item()\n", encoding="utf-8"
        )
        found = _scan_violations(root)
        assert [(v["method"], v["call"]) for v in found] == [("_compute_losses", "item()")]
