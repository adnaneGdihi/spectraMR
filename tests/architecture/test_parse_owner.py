"""The shared parse owner in ``_fitness_lib``: sharing, staleness, failures, budget, no mutation.

Every architecture scan of a real ``src/`` file parses through ``parse_file``, so one
detector that mutated a cached tree, or a stale entry served to a planted file, would
corrupt every later finding in the session.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path

import pytest

from . import _fitness_lib as lib
from ._constructor_owner_table import RULES
from ._constructor_owners import Scanner
from ._name_surfaces_static import alias_table_entries
from ._paradigm_dispatch import find_paradigm_branches
from .test_device_backend_ssot import count_vendor_names
from .test_device_resolved_through_compute_device import count_device_fallbacks
from .test_model_rank_read_through_resolver import raw_rank_reads
from .test_no_dict_gate_on_batch import scan_module
from .test_no_stray_prints import _PrintFinder
from .test_seed_fields_declared import seed_fields
from .test_seed_sites_controlled import seed_sites
from .test_ssot_data_io import find_io_calls_in_tree
from .test_ssot_physics import tree_uses_raw_torch_fft
from .test_strategies_read_live_iteration import violations_in_tree
from .test_training_loop_discipline import (
    _BannedCallFinder,
    _deferred_callables,
    _functions_outermost,
    _ImplicitSyncFinder,
    _package_imports,
    _self_calls,
)

pytestmark = pytest.mark.architecture

_STRATEGIES = lib.SRC_ROOT / "infrastructure" / "training" / "strategies"
_SAMPLE = [
    _STRATEGIES / "base.py",
    *lib.src_files(_STRATEGIES / "diffusion")[:3],
    *lib.src_files(lib.SRC_ROOT / "config")[:3],
]


@pytest.fixture
def fresh_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty cache tables, so admission does not depend on what earlier tests filled."""
    monkeypatch.setattr(lib, "_texts", {})
    monkeypatch.setattr(lib, "_trees", {})
    monkeypatch.setattr(lib, "_file_lists", {})
    monkeypatch.setattr(lib, "_tree_bytes", 0)


@pytest.fixture
def private_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the cache at ``tmp_path`` with empty tables, so the cached path itself is exercised."""
    monkeypatch.setattr(lib, "_CACHED_ROOT", tmp_path.resolve())
    monkeypatch.setattr(lib, "_texts", {})
    monkeypatch.setattr(lib, "_trees", {})
    monkeypatch.setattr(lib, "_file_lists", {})
    monkeypatch.setattr(lib, "_tree_bytes", 0)
    return tmp_path


def _same_size_rewrite(path: Path, text: str) -> None:
    """Rewrite ``path`` at the same size and restore its mtime: the worst case for a stat key."""
    st = path.stat()
    assert len(text.encode()) == st.st_size
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


@pytest.mark.usefixtures("fresh_tables")
def test_a_real_source_file_is_parsed_once() -> None:
    path = _STRATEGIES / "base.py"
    assert lib.parse_file(path) is lib.parse_file(path)
    assert lib.src_files(_STRATEGIES) == lib.src_files(_STRATEGIES)


def test_a_planted_file_is_never_served_stale(tmp_path: Path) -> None:
    """Outside the real ``src/`` nothing is cached, even when size and mtime are unchanged."""
    plant = tmp_path / "plant.py"
    plant.write_text("a = 1\n", encoding="utf-8")
    assert ast.unparse(lib.parse_file(plant)) == "a = 1"
    _same_size_rewrite(plant, "b = 2\n")
    assert ast.unparse(lib.parse_file(plant)) == "b = 2"
    assert lib.read_source(plant) == "b = 2\n"
    (tmp_path / "late.py").write_text("c = 3\n", encoding="utf-8")
    assert [p.name for p in lib.src_files(tmp_path)] == ["late.py", "plant.py"]


def test_a_cached_entry_is_replaced_when_the_file_changes(private_cache: Path) -> None:
    plant = private_cache / "m.py"
    plant.write_text("a = 1\n", encoding="utf-8")
    first = lib.parse_file(plant)
    assert lib.parse_file(plant) is first
    plant.write_text("a = 10\n", encoding="utf-8")
    assert ast.unparse(lib.parse_file(plant)) == "a = 10"
    assert lib._tree_bytes == plant.stat().st_size


def test_a_parse_failure_is_raised_every_time_and_never_cached(private_cache: Path) -> None:
    plant = private_cache / "broken.py"
    plant.write_text("def f(:\n", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(SyntaxError) as exc:
            lib.parse_file(plant)
        assert exc.value.filename == str(plant)
    assert lib._parse(plant) is None
    assert not lib._trees


def test_the_owner_takes_no_parse_options() -> None:
    """``type_comments``/``feature_version`` change the tree; a site needing them parses itself."""
    assert list(inspect.signature(lib.parse_file).parameters) == ["path"]


def test_admission_stops_at_the_byte_budget(
    private_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lib, "TREE_BUDGET_BYTES", 15)
    paths = []
    for name in ("a", "b", "c"):
        paths.append(private_cache / f"{name}.py")
        paths[-1].write_text(f"{name} = 1\n", encoding="utf-8")  # 6 bytes each
    trees = [lib.parse_file(p) for p in paths]
    assert [lib.parse_file(p) is t for p, t in zip(paths, trees, strict=True)] == [
        True,
        True,
        False,
    ]
    assert lib._tree_bytes == 12


def _snapshot(tree: ast.AST) -> str:
    return ast.dump(tree, include_attributes=True)


def _extra_attributes(tree: ast.AST) -> list[str]:
    return [
        f"{type(n).__name__}.{k}"
        for n in ast.walk(tree)
        for k in vars(n)
        if k not in n._fields and k not in n._attributes
    ]


@pytest.mark.usefixtures("fresh_tables")
@pytest.mark.parametrize("path", _SAMPLE, ids=lambda p: lib.rel(p))
def test_no_detector_mutates_a_shared_tree(path: Path) -> None:
    tree = lib.parse_file(path)
    before = _snapshot(tree)
    find_io_calls_in_tree(tree)
    tree_uses_raw_torch_fft(tree)
    scan_module(tree)
    violations_in_tree(tree)
    _PrintFinder().visit(tree)
    find_paradigm_branches(tree)
    alias_table_entries(tree, lib.rel(path))
    count_vendor_names(tree)
    count_device_fallbacks(tree)
    raw_rank_reads(tree)
    seed_sites(tree, lib.rel(path))
    seed_fields(tree)
    lib.find_string_dispatch(tree, min_branches=3)
    lib.find_exception_dispatch(tree)
    Scanner({lib.rel(path): path}, RULES).sites()
    _package_imports(tree)
    for fn in _functions_outermost(tree):
        _self_calls(fn)
        deferred = _deferred_callables(fn)
        for finder in (_BannedCallFinder(deferred), _ImplicitSyncFinder(deferred)):
            for child in fn.body:
                finder.visit(child)
    assert lib.parse_file(path) is tree
    assert _snapshot(tree) == before
    assert _extra_attributes(tree) == []


def test_the_tripwire_sees_an_annotation_and_a_structural_edit(tmp_path: Path) -> None:
    """Planted mutations: a parent pointer, then a dropped statement, must both be seen."""
    plant = tmp_path / "m.py"
    plant.write_text("a = 1\nb = 2\n", encoding="utf-8")
    tree = lib.parse_file(plant)
    before = _snapshot(tree)
    assert _extra_attributes(tree) == []
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    assert "Assign.parent" in _extra_attributes(tree)
    tree.body.pop()
    assert _snapshot(tree) != before
