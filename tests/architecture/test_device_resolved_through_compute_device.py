"""Fitness function: a device is chosen only by ``spectramr.core.compute_device`` (rule 9b).

The intent of the accelerated-run contract is that heavy code never picks its own
device. ``"cuda" if torch.cuda.is_available() else "cpu"`` is the shape that breaks it:
on a GPU-less node it silently lands on CPU, which ``resolve_compute_device`` refuses.
The Bend law set ``verification/bend/runtime/device_contract`` proves the policy; this
gate is the half that says code reaches the policy instead of deciding beside it.

Ratcheted: the sites that predate the gate are baselined per file with a count, and the
count may only fall. A new file with the shape, or a baselined file that gains one, fails.
"""

from __future__ import annotations

import ast

import pytest

from ._fitness_lib import _parse, grown_measurements, iter_src_files, load_baseline, ratchet, rel

pytestmark = pytest.mark.architecture

BASELINE = "device_fallback.txt"
HEADER = "Device chosen beside spectramr.core.compute_device (rule 9b); counts may only fall"


def _probes_cuda(node: ast.AST) -> bool:
    """Whether ``node`` contains a ``<...>.cuda.is_available()`` (or ``cuda.is_available()``) call."""
    for sub in ast.walk(node):
        if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)):
            continue
        if sub.func.attr != "is_available":
            continue
        owner = sub.func.value
        if (isinstance(owner, ast.Attribute) and owner.attr == "cuda") or (
            isinstance(owner, ast.Name) and owner.id == "cuda"
        ):
            return True
    return False


def _names_device(node: ast.AST | None) -> bool:
    """A string constant naming a device: ``"cpu"``, ``"cuda"`` or ``"cuda:<n>"``."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value == "cpu" or node.value.split(":", 1)[0] == "cuda")
    )


def _assigns_cpu(body: list[ast.stmt]) -> bool:
    return any(
        isinstance(stmt, ast.Assign | ast.AnnAssign)
        and any(_names_device(sub) and sub.value == "cpu" for sub in ast.walk(stmt))
        for stmt in body
    )


def count_device_fallbacks(tree: ast.Module) -> int:
    """Device choices made from ``cuda.is_available()`` rather than through compute_device."""
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp) and _probes_cuda(node.test):
            found += _names_device(node.body) or _names_device(node.orelse)
        elif isinstance(node, ast.If) and _probes_cuda(node.test):
            found += _assigns_cpu(node.body) or _assigns_cpu(node.orelse)
    return found


def scan_device_fallbacks() -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files():
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{rel(path)} does not parse; the device gate cannot read it")
        n = count_device_fallbacks(tree)
        if n:
            offenders.add(f"{rel(path)} ({n} sites)")
    return offenders


def test_no_new_device_choice_beside_compute_device() -> None:
    current = scan_device_fallbacks()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Resolve the device through spectramr.core.compute_device (resolve_torch_device), "
        'never `"cuda" if torch.cuda.is_available() else "cpu"` (rule 9b).\n'
        f"new: {sorted(new)}\ngrown: {grown}"
    )


# One plant per shape the rule takes; each must be counted. The last ones must not be.
_PLANTS_RED = {
    "direct": 'd = "cuda" if torch.cuda.is_available() else "cpu"',
    "wrapped_in_torch_device": 'd = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
    "current_device_else_cpu": 'd = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"',
    "negated_test": 'd = "cpu" if not torch.cuda.is_available() else "cuda:0"',
    "aliased_cuda_module": 'from torch import cuda\nd = "cuda" if cuda.is_available() else "cpu"',
    "inside_a_default_argument": 'def f(device="cuda" if torch.cuda.is_available() else "cpu"):\n    pass',
    "inside_a_lambda": 'pick = lambda: "cuda" if torch.cuda.is_available() else "cpu"',
    "indented_in_a_method": (
        "class A:\n    def f(self):\n        if True:\n"
        '            self.d = "cuda" if torch.cuda.is_available() else "cpu"'
    ),
    "statement_form": 'if not torch.cuda.is_available():\n    device = "cpu"',
    "statement_else_branch": 'if torch.cuda.is_available():\n    pass\nelse:\n    device: str = "cpu"',
}
_PLANTS_GREEN = {
    "synchronize_guard": "torch.cuda.synchronize() if torch.cuda.is_available() else None",
    "rng_state_guard": "s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None",
    "hardware_label": 'hw = "GPU" if torch.cuda.is_available() else "CPU"',
    "inside_a_string": "cmd = \"print('cuda' if torch.cuda.is_available() else 'cpu')\"",
    "through_the_contract": 'd = resolve_torch_device("auto", pipeline="train").device',
}


@pytest.mark.parametrize("shape", sorted(_PLANTS_RED))
def test_planted_violation_is_counted(shape: str) -> None:
    assert count_device_fallbacks(ast.parse(_PLANTS_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_PLANTS_GREEN))
def test_compliant_code_is_not_counted(shape: str) -> None:
    assert count_device_fallbacks(ast.parse(_PLANTS_GREEN[shape])) == 0
