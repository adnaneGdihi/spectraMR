"""Fitness function: a vendor's device API is named only by its backend (rule 9b, 16, 17).

``spectramr.core.device_backend`` is the one place that says how to talk to CUDA (and MPS, CPU);
``spectramr.core.compute_device`` is the one place that says which device a run uses. Anywhere
else, ``torch.cuda.*``, the strings ``"cuda"`` / ``"cuda:N"`` and the collective backend
``"nccl"`` are a hardcoded backend: they silently mean "CUDA only" on a node that is not.

Ratcheted per file: the sites that predate the layer are baselined with a count, and the count
may only fall. A baseline entry for a file that no longer offends is stale and fails, so the
baseline is lowered in the same change that fixes the file.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from ._fitness_lib import (
    _parse,
    baseline_identity,
    baseline_measurement,
    grown_measurements,
    iter_src_files,
    load_baseline,
    ratchet,
    rel,
    stale_entries,
)

pytestmark = pytest.mark.architecture

BASELINE = "device_backend.txt"
HEADER = "Vendor device API named outside core/device_backend (rule 9b/16/17); counts may only fall"
#: The backend that means CUDA, and the policy owner whose job is to name devices.
EXEMPT = frozenset(
    {
        "src/spectramr/core/device_backend/cuda.py",
        "src/spectramr/core/compute_device.py",
    }
)
_VENDOR_STRINGS = ("cuda", "nccl")
#: Per-site carve-outs, keyed by file and ``Class.field``: only the string constants inside that
#: field's ``Literal[...]`` annotation are skipped; its default, description and the rest of the
#: file are still counted. Each entry says why the vendor word is not a device there.
ALLOWED_LITERAL_CHOICES: dict[tuple[str, str], str] = {
    ("src/spectramr/config/schemas/data/root_fields_core.py", "_DataCoreFields.nufft_backend"): (
        "names a NUFFT implementation (the Rust CUDA kernel) a YAML arm chooses, not a torch "
        "device; the device stays the run's, and a backend that cannot serve it raises"
    ),
}


def _docstring_nodes(tree: ast.Module) -> set[int]:
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, owners) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.add(id(first.value))
    return found


def _is_torch_cuda_attr(node: ast.Attribute) -> bool:
    """``torch.cuda.<x>`` or, after ``from torch import cuda``, ``cuda.<x>``."""
    owner = node.value
    if isinstance(owner, ast.Attribute):
        return (
            owner.attr == "cuda" and isinstance(owner.value, ast.Name) and owner.value.id == "torch"
        )
    return isinstance(owner, ast.Name) and owner.id == "cuda"


def _is_bare_torch_cuda(node: ast.AST, owners: set[int]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "cuda"
        and isinstance(node.value, ast.Name)
        and node.value.id == "torch"
        and id(node) not in owners
    )


def _is_aliased_cuda_import(node: ast.AST) -> bool:
    return isinstance(node, ast.Import) and any(
        alias.name == "torch.cuda" and alias.asname for alias in node.names
    )


def _is_vendor_string(value: str) -> bool:
    return value in _VENDOR_STRINGS or value.startswith("cuda:")


def _is_literal_subscript(node: ast.AST) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    head = node.value
    return (isinstance(head, ast.Name) and head.id == "Literal") or (
        isinstance(head, ast.Attribute) and head.attr == "Literal"
    )


def _allowed_choice_nodes(tree: ast.Module, symbols: frozenset[str]) -> set[int]:
    """String constants inside ``Literal[...]`` of the annotated fields named ``Class.field``."""
    found: set[int] = set()
    if not symbols:
        return found
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for stmt in cls.body:
            if not (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and f"{cls.name}.{stmt.target.id}" in symbols
            ):
                continue
            for sub in ast.walk(stmt.annotation):
                if _is_literal_subscript(sub):
                    found.update(id(c) for c in ast.walk(sub.slice) if isinstance(c, ast.Constant))
    return found


def _allowed_symbols(name: str) -> frozenset[str]:
    return frozenset(sym for (path, sym) in ALLOWED_LITERAL_CHOICES if path == name)


def count_vendor_names(tree: ast.Module, allowed: frozenset[str] = frozenset()) -> int:
    """Hardcoded-backend sites in ``tree``: ``torch.cuda.*`` accesses and vendor string literals.

    ``allowed`` names ``Class.field`` annotations whose ``Literal`` choices are not devices.
    """
    skipped = _docstring_nodes(tree) | _allowed_choice_nodes(tree, allowed)
    # ``x = torch.cuda`` hides every later ``x.<call>``: count the bare module reference once.
    owners = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    found = 0
    for node in ast.walk(tree):
        if (
            _is_bare_torch_cuda(node, owners)
            or _is_aliased_cuda_import(node)
            or (isinstance(node, ast.Attribute) and _is_torch_cuda_attr(node))
            or (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in skipped
                and _is_vendor_string(node.value)
            )
        ):
            found += 1
    return found


def scan_vendor_names(
    paths: Iterable[Path] | None = None, name_of: Callable[[Path], str] = rel
) -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files() if paths is None else paths:
        if name_of(path) in EXEMPT:
            continue
        tree = _parse(path)
        if tree is None:
            raise AssertionError(
                f"{name_of(path)} does not parse; the device-backend gate cannot read it"
            )
        n = count_vendor_names(tree, _allowed_symbols(name_of(path)))
        if n:
            offenders.add(f"{name_of(path)} ({n} sites)")
    return offenders


def test_no_new_hardcoded_backend_names() -> None:
    current = scan_vendor_names()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Ask spectramr.core.device_backend (backend_for / accelerator_backends) instead of naming "
        'torch.cuda, "cuda" or "nccl" (rule 9b/16/17).\n'
        f"new: {sorted(new)}\ngrown: {grown}"
    )


def test_baseline_has_no_stale_entries() -> None:
    stale = stale_entries(BASELINE, scan_vendor_names())
    assert not stale, (
        f"These files no longer name a backend; delete their baseline lines: {sorted(stale)}"
    )


def fallen_measurements(baselined: set[str], current: set[str]) -> dict[str, tuple[int, int]]:
    """Files whose measured count is below the recorded one: headroom a regression could refill."""
    recorded = {}
    for entry in baselined:
        m = baseline_measurement(entry)
        if m is not None:
            recorded[baseline_identity(entry)] = m
    out: dict[str, tuple[int, int]] = {}
    for entry in current:
        ident, now = baseline_identity(entry), baseline_measurement(entry)
        if now is not None and ident in recorded and now < recorded[ident]:
            out[ident] = (recorded[ident], now)
    return out


def test_baseline_counts_are_tight() -> None:
    fallen = fallen_measurements(load_baseline(BASELINE), scan_vendor_names())
    assert not fallen, (
        "These files now name fewer backends than their baseline allows; lower the recorded "
        f"count so the headroom cannot be refilled: {fallen}"
    )


def test_a_fallen_count_is_reported_and_a_tight_one_is_not() -> None:
    assert fallen_measurements({"a.py (5 sites)"}, {"a.py (2 sites)"}) == {"a.py": (5, 2)}
    assert fallen_measurements({"a.py (5 sites)"}, {"a.py (5 sites)"}) == {}
    assert fallen_measurements({"a.py (5 sites)"}, {"a.py (7 sites)"}) == {}


def test_the_exempt_files_exist_and_would_otherwise_offend() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in EXEMPT:
        path = root / name
        assert path.is_file(), f"{name} moved; update EXEMPT"
        tree = _parse(path)
        assert tree is not None and count_vendor_names(tree) > 0, (
            f"{name} no longer needs an exemption"
        )


# One plant per shape the rule takes; each must be counted once. The last ones must not be.
_RED = {
    "empty_cache_call": "import torch\ntorch.cuda.empty_cache()",
    "is_available_probe": "import torch\nok = torch.cuda.is_available()",
    "aliased_module": "from torch import cuda\nn = cuda.device_count()",
    "assigned_alias": "import torch\nc = torch.cuda\nc.synchronize()",
    "import_as_alias": "import torch.cuda as tc\ntc.synchronize()",
    "autocast_literal": 'import torch\nwith torch.amp.autocast("cuda", enabled=False):\n    pass',
    "signature_default": 'def f(device="cuda"):\n    pass',
    "type_comparison": 'ok = x.device.type == "cuda"',
    "indexed_spelling": 'd = "cuda:0"',
    "fstring_index": 'd = f"cuda:{i}"',
    "startswith_probe": 'ok = str(d).startswith("cuda")',
    "collective_backend": 'dist.init_process_group(backend="nccl")',
    "inside_a_method": "class A:\n    def f(self):\n        torch.cuda.synchronize()",
}
_GREEN = {
    "through_the_backend": "b = backend_for(x.device)\nb.manual_seed_all(3)",
    "policy_call": 'd = resolve_torch_device("auto", pipeline="train").device',
    "cpu_and_gloo": 'a = "cpu"\nb = "gloo"',
    "a_docstring": 'def f():\n    """Runs on cuda via nccl."""\n    return 1',
    "a_module_docstring": '"""torch.cuda and "cuda" here are prose."""\nx = 1',
    "a_method_named_cuda": "y = model.cuda_graph_pool",
    "a_comment": '# device = "cuda"\nx = 1',
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_violation_is_counted(shape: str) -> None:
    assert count_vendor_names(ast.parse(_RED[shape])) >= 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_compliant_code_is_not_counted(shape: str) -> None:
    assert count_vendor_names(ast.parse(_GREEN[shape])) == 0


def test_a_planted_file_is_reported_with_its_count(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text('import torch\ntorch.cuda.synchronize()\nd = "cuda"\n')
    assert scan_vendor_names([planted], name_of=lambda p: p.name) == {"planted.py (2 sites)"}
    exempt = tmp_path / "cuda.py"
    exempt.write_text(planted.read_text())
    assert (
        scan_vendor_names([exempt], name_of=lambda p: "src/spectramr/core/device_backend/cuda.py")
        == set()
    )


def test_the_allowed_literal_choices_exist_and_would_otherwise_offend() -> None:
    root = Path(__file__).resolve().parents[2]
    for (name, symbol), reason in ALLOWED_LITERAL_CHOICES.items():
        assert reason.strip(), f"{name}::{symbol} needs a reason"
        tree = _parse(root / name)
        assert tree is not None, f"{name} moved; update ALLOWED_LITERAL_CHOICES"
        assert _allowed_choice_nodes(tree, frozenset({symbol})), (
            f"{name}::{symbol} has no Literal choice left; delete its allow-list entry"
        )
        assert count_vendor_names(tree) > count_vendor_names(tree, frozenset({symbol})), (
            f"{name}::{symbol} no longer names a vendor word; delete its allow-list entry"
        )


_ALLOWED_FILE = "src/spectramr/config/schemas/data/root_fields_core.py"
_ALLOWED_FIELD = (
    "class _DataCoreFields(BaseModel):\n"
    '    nufft_backend: Literal["torchkbnufft", "native", "cuda"] = Field(default="native")\n'
)
# Each plant is a whole file scanned under the given path; the allow-list must not reach it.
_CARVE_OUT_RED = {
    "device_literal_in_the_allowed_file": (
        _ALLOWED_FILE,
        _ALLOWED_FIELD + '    device: Literal["cpu", "cuda"] = "cpu"\n',
    ),
    "default_of_the_allowed_field": (
        _ALLOWED_FILE,
        "class _DataCoreFields(BaseModel):\n"
        '    nufft_backend: Literal["native", "cuda"] = "cuda"\n',
    ),
    "same_field_in_another_class": (
        _ALLOWED_FILE,
        _ALLOWED_FIELD + 'class Other(BaseModel):\n    nufft_backend: Literal["native", "cuda"]\n',
    ),
    "module_level_literal_in_the_allowed_file": (
        _ALLOWED_FILE,
        _ALLOWED_FIELD + 'Device = Literal["cpu", "cuda"]\n',
    ),
    "unlisted_literal_elsewhere": (
        "src/spectramr/config/schemas/data/other_fields.py",
        _ALLOWED_FIELD,
    ),
}


@pytest.mark.parametrize("shape", sorted(_CARVE_OUT_RED))
def test_the_literal_carve_out_does_not_hide_a_device(tmp_path: Path, shape: str) -> None:
    name, source = _CARVE_OUT_RED[shape]
    planted = tmp_path / "planted.py"
    planted.write_text(source)
    assert scan_vendor_names([planted], name_of=lambda _p: name) == {f"{name} (1 sites)"}


def test_the_allowed_literal_choice_passes(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(_ALLOWED_FIELD)
    assert scan_vendor_names([planted], name_of=lambda _p: _ALLOWED_FILE) == set()
    aliased = "import typing\n" + _ALLOWED_FIELD.replace("Literal[", "typing.Literal[")
    planted.write_text(aliased)
    assert scan_vendor_names([planted], name_of=lambda _p: _ALLOWED_FILE) == set()
