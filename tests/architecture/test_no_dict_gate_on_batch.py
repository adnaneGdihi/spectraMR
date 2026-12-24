"""No ``isinstance(<batch>, dict)`` gate in ``strategies/`` outside a reasoned allowlist.

The training loop hands every strategy a ``TrainingBatch`` dataclass, for which
``isinstance(batch, dict)`` is always False. A gate written that way disables its branch
silently (or raises at step 1) on the production path. Read fields with
``read_batch_field`` / the mapping protocol instead. A site stays only when the object it
tests really is a dict, or when it has its own TrainingBatch branch; each entry says which.

The allowlist is keyed by (file, function) and pins how many gates that function holds, so a
new gate added inside an allowlisted function is still caught.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

from ._fitness_lib import parse_file, src_files

REPO_ROOT = Path(__file__).resolve().parents[2]
STRATEGIES = REPO_ROOT / "src" / "spectramr" / "infrastructure" / "training" / "strategies"

pytestmark = pytest.mark.architecture

BATCH_NAMES = frozenset({"batch", "batch_data", "resolved", "batch_kw"})
_TB = "explicit TrainingBatch branch beside it"
_RAW = "iterates the raw calibration loader, whose batches are dicts or tuples"
_TEXT = "error-message text only"

# (path relative to strategies/, innermost function) -> (number of gates, why a dict test is right).
ALLOWED: dict[tuple[str, str], tuple[int, str]] = {
    ("adversarial_robustness_strategy.py", "_with_input"): (1, _TB),
    ("base_support/loss_orchestration.py", "_resolve_legacy_batch"): (1, "returns a dict unchanged, resolves any other shape"),
    ("bloch_consistent_denoising_strategy.py", "_compute_losses_impl"): (1, _TEXT),
    ("cross_contrast_kspace_diffusion_strategy.py", "_compute_losses_impl"): (1, _TEXT),
    ("multi_param_mapping_strategy.py", "_compute_losses_impl"): (1, _TEXT),
    ("conformal_calibration_strategy.py", "_chained_calibration_batch"): (1, _RAW),
    ("disentangled_strategy.py", "validation_step"): (1, "else leg unpacks a TrainingBatch"),
    ("domain_adaptation.py", "unpack_balancer_batch"): (1, "any non-dict, TrainingBatch included, passes to _unpack_batch"),
    ("domain_adaptation.py", "train_step"): (1, "multi-domain balancer batch is a dict"),
    ("mixins/batch_preparation.py", "_unpack_batch"): (1, "TrainingBatch case precedes it"),
    ("mixins/conditioning_mixin.py", "_domain_conditioning_context"): (
        1,
        "callers pass batch_context, a dict from _as_aux_mapping",
    ),
    ("mixins/metrics_mixin.py", "_identity_values"): (1, "TrainingBatch leg follows"),
    ("mixins/model_validation.py", "validation_step"): (1, "log text only"),
    ("n2n_strategy.py", "_unpack_batch"): (1, "other leg reads TrainingBatch.metadata"),
    ("padnet_strategy.py", "get_meta"): (1, "other leg reads TrainingBatch.metadata"),
    ("xfield_fm_strategy.py", "_prepare_generator_inputs"): (
        1,
        "batch is the batch_context dict from _as_aux_mapping",
    ),
}

_SOURCE_METHODS = frozenset({"get", "pop"})
_COMPARE_OPS = (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)


def _is_batch_expr(node: ast.expr, tainted: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in BATCH_NAMES or node.id in tainted
    if isinstance(node, ast.NamedExpr):
        return _is_batch_expr(node.value, tainted) or _is_resolve_call(node.value)
    if isinstance(node, ast.Subscript):  # kwargs["batch"]
        key = node.slice
        return isinstance(key, ast.Constant) and key.value in BATCH_NAMES
    is_source_call = (  # kwargs.get / kwargs.pop
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _SOURCE_METHODS
        and bool(node.args)
    )
    if is_source_call:
        first = node.args[0]
        return isinstance(first, ast.Constant) and first.value in BATCH_NAMES
    return False


def _is_resolve_call(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (
        f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    ) == "_resolve_legacy_batch"


def _is_batch_source(value: ast.expr | None, tainted: set[str]) -> bool:
    return value is not None and (_is_resolve_call(value) or _is_batch_expr(value, tainted))


def _mentions_dict(node: ast.expr) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "dict" for n in ast.walk(node))


def _is_type_of_batch(node: ast.expr, tainted: set[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "type"
        and len(node.args) == 1
        and _is_batch_expr(node.args[0], tainted)
    )


def _is_gate(node: ast.AST, tainted: set[str]) -> bool:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
        and len(node.args) == 2
    ):
        return _is_batch_expr(node.args[0], tainted) and _mentions_dict(node.args[1])
    if isinstance(node, ast.Compare) and all(isinstance(op, _COMPARE_OPS) for op in node.ops):
        operands = [node.left, *node.comparators]  # type(batch) is dict
        return any(_is_type_of_batch(o, tainted) for o in operands) and any(
            isinstance(o, ast.Name) and o.id == "dict" for o in operands
        )
    return False


def _batch_params(call: ast.Call, func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters of ``func`` that ``call`` hands a batch-named value to, by position or keyword."""
    params = [a.arg for a in (*func.args.posonlyargs, *func.args.args)]
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    out = {params[i] for i, a in enumerate(call.args) if i < len(params) and _is_batch_expr(a, set())}
    kw = {k.arg for k in call.keywords if k.arg and _is_batch_expr(k.value, set())}
    return out | (kw & {a.arg for a in (*func.args.args, *func.args.kwonlyargs)})


def _receiver_params(tree: ast.AST) -> dict[str, set[str]]:
    """Function name -> parameters that some call in the module feeds a batch (any param name)."""
    funcs = {
        n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    recv: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        if name in funcs:
            recv.setdefault(name, set()).update(_batch_params(node, funcs[name]))
    return recv


def scan_source(source: str) -> list[tuple[str, int]]:
    """``(innermost function, line)`` of every dict gate on a batch variable in ``source``.

    A batch variable is a BATCH_NAMES name, anything assigned from one, and any parameter of a
    function in the same module that a call hands such a value to (``data`` in ``f(batch)``).
    """
    return scan_module(ast.parse(source))


def scan_module(tree: ast.Module) -> list[tuple[str, int]]:
    """:func:`scan_source` on an already-parsed module."""
    hits: list[tuple[str, int]] = []
    receivers = _receiver_params(tree)

    def visit(node: ast.AST, func: str, tainted: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func, tainted = node.name, set(tainted) | receivers.get(node.name, set())
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and _is_batch_source(node.value, tainted):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            tainted.update(t.id for t in targets if isinstance(t, ast.Name))
        if isinstance(node, ast.NamedExpr) and _is_batch_source(node.value, tainted):
            tainted.add(node.target.id)
        if _is_gate(node, tainted):
            hits.append((func, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, func, tainted)

    visit(tree, "<module>", set())
    return hits


def _all_sites() -> list[tuple[str, str, int]]:
    out = []
    for path in src_files(STRATEGIES):
        rel = path.relative_to(STRATEGIES).as_posix()
        out.extend((rel, func, line) for func, line in scan_module(parse_file(path)))
    return out


def audit(sites: list[tuple[str, str, int]], allowed: dict) -> list[str]:
    """Every site that is not allowlisted, plus every allowlist entry whose count is wrong."""
    counts = Counter((rel, func) for rel, func, _ in sites)
    problems = []
    for (rel, func), n in sorted(counts.items()):
        if (rel, func) not in allowed:
            lines = [str(line) for r, f, line in sites if (r, f) == (rel, func)]
            problems.append(f"{rel}:{','.join(lines)} in {func}: not allowlisted")
        elif n != allowed[(rel, func)][0]:
            problems.append(f"{rel} {func}: {n} gate(s), allowlist pins {allowed[(rel, func)][0]}")
    problems += [f"{k}: stale allowlist entry" for k in sorted(set(allowed) - set(counts))]
    return problems


def test_no_unreasoned_dict_gate_on_a_batch():
    problems = audit(_all_sites(), ALLOWED)
    assert not problems, (
        "isinstance(<batch>, dict) is False for a TrainingBatch; use read_batch_field or the "
        "mapping protocol, or pin a reasoned ALLOWED entry:\n" + "\n".join(problems)
    )


PLANTED = [
    "def f(batch):\n    if isinstance(batch, dict):\n        pass\n",
    "def f(batch_data):\n    return not isinstance(batch_data, dict)\n",
    "def f(resolved):\n    return resolved if isinstance(resolved, dict) else None\n",
    "def f(**kwargs):\n    return isinstance(kwargs.get('batch'), dict)\n",
    "def f(**kwargs):\n    return isinstance(kwargs['batch'], dict)\n",
    "def f(batch):\n    return isinstance(batch, (dict, list))\n",
    "def f(batch):\n    return isinstance(batch, dict | list)\n",
    "def f(self, x, kwargs):\n    b = self._resolve_legacy_batch(x, kwargs)\n    return isinstance(b, dict)\n",
    "def f(kwargs):\n    b = kwargs.get('batch')\n    return isinstance(b, dict)\n",
    "def f(kwargs):\n    b = kwargs.pop('batch', {})\n    return isinstance(b, dict)\n",
    "def f(kwargs):\n    b: object = kwargs.get('batch')\n    return isinstance(b, dict)\n",
    "def f(kwargs):\n    b = kwargs['batch']\n    return isinstance(b, dict)\n",
    "def f(batch):\n    b = batch\n    return isinstance(b, dict)\n",
    "def f(kwargs):\n    return isinstance((b := kwargs.get('batch')), dict)\n",
    "def f(kwargs):\n    if (b := kwargs.get('batch')) is not None:\n        return isinstance(b, dict)\n",
    "def f(batch):\n    return type(batch) is dict\n",
    "def f(batch):\n    return type(batch) == dict\n",
    "def f(batch):\n    return dict is type(batch)\n",
    "def f(batch):\n    return type(batch) is not dict\n",
    "def f(batch):\n    def g():\n        return isinstance(batch, dict)\n    return g\n",
    # A parameter that receives the batch under another name.
    "def g(data):\n    return isinstance(data, dict)\n\ndef f(batch):\n    return g(batch)\n",
    "def g(data):\n    return isinstance(data, dict)\n\ndef f(self, batch):\n    return self.g(batch)\n",
    "def g(self, data):\n    return type(data) is dict\n\ndef f(self, batch):\n    return self.g(data=batch)\n",
    "def g(x):\n    return isinstance(x, dict | list)\n\ndef f(kwargs):\n    return g(kwargs.get('batch'))\n",
]


@pytest.mark.parametrize("snippet", PLANTED)
def test_planted_violation_turns_the_scan_red(snippet):
    assert scan_source(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        "def f(out):\n    return isinstance(out, dict)\n",
        "def f(batch):\n    return isinstance(batch, torch.Tensor)\n",
        "def f(batch):\n    return read_batch_field(batch, 'x')\n",
        "def f(out):\n    return type(out) is dict\n",
        "def f(batch):\n    return type(batch) is torch.Tensor\n",
        "def g(data):\n    return isinstance(data, dict)\n\ndef f(out):\n    return g(out)\n",
    ],
)
def test_clean_snippet_stays_green(snippet):
    assert not scan_source(snippet)


def test_a_new_gate_inside_an_allowlisted_function_is_caught():
    one = "def g(batch):\n    return isinstance(batch, dict)\n"
    two = (
        "def g(batch):\n    a = isinstance(batch, dict)\n    return a or isinstance(batch, dict)\n"
    )
    allowed = {("x.py", "g"): (1, "reason")}
    sites = lambda src: [("x.py", f, n) for f, n in scan_source(src)]  # noqa: E731
    assert not audit(sites(one), allowed)
    assert audit(sites(two), allowed), "a second gate in an allowlisted function must be reported"
    assert audit(sites(one), {}), "an un-allowlisted gate must be reported"
    assert audit([], allowed), "a stale allowlist entry must be reported"
