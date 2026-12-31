"""SPEC-LIFECYCLE-001 X8: the config-declared compute budget, its analytic bound and the epoch-0 refusal."""

import ast
import inspect
from pathlib import Path

import pytest
import torch

from spectramr.core import memory_budget_declared as declared
from spectramr.core.memory_budget import MemoryBudgetError

_SYNC_CALLS = {"synchronize", "item", "cpu", "numpy", "empty_cache"}


def _sync_calls(source: str) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(source)):
        is_attr_call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        if is_attr_call and node.func.attr in _SYNC_CALLS:
            found.add(node.func.attr)
    return found


def _reads_peak(source: str, fn: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            return any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "max_memory_allocated"
                for n in ast.walk(node)
            )
    return False


def test_the_sync_scan_flags_planted_syncs_and_passes_a_clean_read() -> None:
    clean = "def f(d):\n    return torch.cuda.max_memory_allocated(d) / 1e9\n"
    assert _reads_peak(clean, "f") and not _sync_calls(clean)
    planted = (
        "def f(d):\n    torch.cuda.synchronize(d)\n"
        "    return torch.cuda.max_memory_allocated(d).item()\n"
    )
    assert _sync_calls(planted) == {"synchronize", "item"}
    assert not _reads_peak("def g():\n    return 0\n", "g")


def test_the_epoch_hook_driver_enforces_the_budget_through_the_declared_module() -> None:
    from spectramr.infrastructure.training.strategies import lifecycle

    source = inspect.getsource(lifecycle)
    assert "enforce_after_epoch0" in source and "max_memory_allocated" not in source


def test_a_measured_peak_over_the_declaration_raises_memory_budget_error() -> None:
    with pytest.raises(MemoryBudgetError):
        declared.refuse_measured_peak(8.0, 9.0)


def test_a_measured_peak_within_the_declaration_passes() -> None:
    assert declared.refuse_measured_peak(8.0, 7.9) is None


def test_an_unset_budget_checks_nothing() -> None:
    assert declared.enforce_after_epoch0(None, torch.device("cpu")) is None


def test_epoch_0_end_refuses_a_stubbed_allocator_reading_over_the_declaration(monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # the backend reads counters only when CUDA is present
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: int(9e9))
    with pytest.raises(MemoryBudgetError):
        declared.enforce_after_epoch0(8.0, torch.device("cuda", 0))


def test_the_peak_read_is_in_decimal_gb_and_cpu_reads_none(monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # the backend reads counters only when CUDA is present
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: int(2e9))
    assert declared.read_peak_memory_gb(torch.device("cuda", 0)) == pytest.approx(2.0)
    assert declared.read_peak_memory_gb(torch.device("cpu")) is None


def test_max_memory_allocated_is_read_without_a_device_sync() -> None:
    source = Path(inspect.getsourcefile(declared)).read_text()
    assert _reads_peak(source, "read_peak_memory_gb")
    assert not _sync_calls(source)


def test_a_strategy_declares_estimate_facts_and_no_limit() -> None:
    assert not hasattr(declared.ComputeBudget(), "peak_memory_gb")
    with pytest.raises(ValueError, match="activation_expansion"):
        declared.ComputeBudget(activation_expansion=0.5)


def test_the_budget_knob_is_unset_by_default_and_refuses_nonsense() -> None:
    from spectramr.config.schemas.optimization import MemoryConfigSchema

    assert MemoryConfigSchema().peak_budget_gb is None
    assert MemoryConfigSchema(peak_budget_gb=30).peak_budget_gb == 30
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MemoryConfigSchema(peak_budget_gb=bad)


def test_the_estimate_is_analytic_and_grows_with_the_declared_graphs() -> None:
    one = declared.estimate_step_gb(2, 1, 1000)
    assert one == pytest.approx(2 * 1000 * 4 / 1e9)
    assert declared.estimate_step_gb(2, 1, 1000, graphs=5) == pytest.approx(5 * one)


def test_the_config_estimate_reads_shapes_and_names_what_is_undeclared() -> None:
    budget = declared.ComputeBudget(activation_graphs_path="training.ssdu.num_masks")
    cfg = {
        "data": {"loader": {"batch_size": 2}, "sampling": {"patch_size": [8, 8, 1]}},
        "model": {"in_channels": 3},
        "training": {"ssdu": {"num_masks": 5}},
    }
    gb, _ = declared.estimate_for_config(budget, cfg)
    assert gb == pytest.approx(declared.estimate_step_gb(2, 3, 64, graphs=5))
    cfg["data"]["sampling"]["patch_size"] = "auto"
    gb, why = declared.estimate_for_config(budget, cfg)
    assert gb is None and "patch_size" in why
