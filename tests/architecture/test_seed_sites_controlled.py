"""Fitness function: a random stream is seeded only through ``spectramr.core.seeding`` (seed handler).

A seed site beside the handler is a stream a user cannot determine from ``run.seed`` and ``run.seeds``.
The sites that predate the gate are baselined per file with a count that may only fall; a function
that must stay uncontrolled is named in ``core.seed_streams.UNCONTROLLED`` with a reason, which
provenance stamps.
"""

from __future__ import annotations

import ast

import pytest

from spectramr.core.seed_streams import UNCONTROLLED

from ._fitness_lib import _parse, grown_measurements, iter_src_files, load_baseline, ratchet, rel

pytestmark = pytest.mark.architecture

BASELINE = "uncontrolled_seed_sites.txt"
HEADER = "Seed sites beside spectramr.core.seeding (seed handler); counts may only fall"
EXEMPT = (
    "src/spectramr/core/seeding.py",
    "src/spectramr/core/seed_draws.py",
    "src/spectramr/core/seed_libraries.py",
    # Per-device seeding primitive that seed_libraries and rng_scope call.
    "src/spectramr/core/device_backend/cpu.py",
    "src/spectramr/core/device_backend/cuda.py",
    "src/spectramr/core/device_backend/mps.py",
)

_SEEDING_CALLS = {
    "torch.Generator",
    "torch.random.manual_seed",
    "numpy.random.seed",
    "numpy.random.default_rng",
    "numpy.random.RandomState",
    "random.seed",
    "random.Random",
}
_SEEDING_METHODS = {"manual_seed", "manual_seed_all"}


def _aliases(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = aliases.get(node.id, node.id)
    return ".".join([root, *reversed(parts)])


def _is_seed_site(call: ast.Call, aliases: dict[str, str]) -> bool:
    name = _dotted(call.func, aliases)
    if name is None:
        return isinstance(call.func, ast.Attribute) and call.func.attr in _SEEDING_METHODS
    leaf = name.rsplit(".", 1)[-1]
    if name in _SEEDING_CALLS or leaf in _SEEDING_METHODS:
        return True
    return leaf.endswith("Sampler") and any(k.arg == "seed" for k in call.keywords)


def _qualnames(tree: ast.Module) -> dict[int, str]:
    owner: dict[int, str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}.{child.name}" if prefix else child.name
                for sub in ast.walk(child):
                    owner[id(sub)] = name
                visit(child, name)
            else:
                visit(child, prefix)

    visit(tree, "")
    return owner


def seed_sites(tree: ast.Module, path: str) -> int:
    """Seed sites in ``tree`` not exempted by name; ``path`` keys the UNCONTROLLED escape hatch."""
    aliases, owner = _aliases(tree), _qualnames(tree)
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _is_seed_site(node, aliases)
        and f"{path}::{owner.get(id(node), '')}" not in UNCONTROLLED
    )


def scan_seed_sites() -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files():
        if rel(path) in EXEMPT:
            continue
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{rel(path)} does not parse; the seed gate cannot read it")
        if n := seed_sites(tree, rel(path)):
            offenders.add(f"{rel(path)} ({n} sites)")
    return offenders


def test_no_new_seed_site_beside_the_handler() -> None:
    current = scan_seed_sites()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Derive the seed through spectramr.core.seeding (SeedPlan.stream / generator), or name the "
        "function in core.seed_streams.UNCONTROLLED with a reason.\n"
        f"new: {sorted(new)}\ngrown: {grown}"
    )


_RED = {
    "manual_seed": "torch.manual_seed(1)",
    "manual_seed_all": "torch.cuda.manual_seed_all(1)",
    "manual_seed_on_generator": "g = make()\ng.manual_seed(1)",
    "torch_generator": "g = torch.Generator()",
    "torch_generator_aliased_module": "import torch as t\ng = t.Generator()",
    "torch_generator_from_import": "from torch import Generator\ng = Generator()",
    "np_random_seed": "import numpy as np\nnp.random.seed(1)",
    "np_random_seed_aliased_submodule": "from numpy import random as npr\nnpr.seed(1)",
    "np_random_seed_from_import": "from numpy.random import seed\nseed(1)",
    "random_seed": "import random\nrandom.seed(1)",
    "random_seed_from_import": "from random import seed as s\ns(1)",
    "default_rng": "import numpy as np\nr = np.random.default_rng(1)",
    "default_rng_from_import": "from numpy.random import default_rng\nr = default_rng(1)",
    "random_state": "import numpy as np\nr = np.random.RandomState(1)",
    "random_Random": "import random\nr = random.Random(1)",
    "sampler_seed_keyword": "s = WeightedRandomSampler(w, 3, seed=1)",
    "inside_a_method": "class A:\n    def f(self):\n        torch.manual_seed(1)",
}
_GREEN = {
    "handler_stream": "g = plan.generator('mask', device='cpu')",
    "sampler_without_seed": "s = RandomSampler(ds)",
    "unrelated_seed_keyword": "x = make(seed=1)",
    "seed_attribute_read": "s = cfg.run.seed",
    "own_random_name": "import secrets\nsecrets.token_bytes(1)",
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_violation_is_counted(shape: str) -> None:
    assert seed_sites(ast.parse(_RED[shape]), "src/spectramr/x.py") == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_compliant_code_is_not_counted(shape: str) -> None:
    assert seed_sites(ast.parse(_GREEN[shape]), "src/spectramr/x.py") == 0


def test_declared_uncontrolled_function_is_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    code = "def f():\n    torch.manual_seed(1)\ndef g():\n    torch.manual_seed(2)"
    monkeypatch.setitem(UNCONTROLLED, "src/spectramr/x.py::f", "test")
    assert seed_sites(ast.parse(code), "src/spectramr/x.py") == 1


def test_only_the_handler_modules_are_exempt() -> None:
    assert EXEMPT == (
        "src/spectramr/core/seeding.py",
        "src/spectramr/core/seed_draws.py",
        "src/spectramr/core/seed_libraries.py",
        "src/spectramr/core/device_backend/cpu.py",
        "src/spectramr/core/device_backend/cuda.py",
        "src/spectramr/core/device_backend/mps.py",
    )
    assert not set(EXEMPT) & {e.split(" ")[0] for e in scan_seed_sites()}
