"""The one owner that reconciles data.precision (held) with the training precision (compute)."""

from __future__ import annotations

import types

import pytest
import torch

import spectramr.pipelines.training as train_mod
from spectramr.config.settings import TrainingSettings
from spectramr.data import precision as data_precision
from spectramr.infrastructure.training import precision_reconciliation as rec

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset():
    yield
    rec._active = None
    data_precision.declare_compute(None)
    data_precision.configure_precision(data_precision.PrecisionPlan())


def _amp(enabled=False, dtype=None):
    return types.SimpleNamespace(enabled=enabled, dtype=dtype)


@pytest.mark.parametrize(
    ("amp", "expected"),
    [
        (_amp(), (False, None)),
        (_amp(True, "float16"), (True, "fp16")),
        (_amp(True, "bfloat16"), (True, "bf16")),
        (_amp(True, "float32"), (False, None)),
    ],
)
@pytest.mark.parametrize("mode", ["single", "half", "header", "double"])
def test_legal_combinations_compute_in_float32(mode, amp, expected) -> None:
    record = rec.reconcile_precision(mode, amp)
    assert (record.compute_real, record.compute_complex) == (torch.float32, torch.complex64)
    assert record.model_input_dtype == record.loss_dtype == torch.float32
    assert (record.amp_enabled, record.amp_dtype) == expected
    stamp = record.provenance()
    assert set(stamp) == {"data_declared", "training_declared", "reconciled"}
    assert stamp["data_declared"] == {"mode": mode}


def test_double_data_in_a_training_run_declares_one_cast_at_the_chain_entry() -> None:
    reconciled = rec.reconcile_precision("double", _amp()).provenance()["reconciled"]
    assert (
        reconciled["held_real"] == "torch.float64" and reconciled["compute_real"] == "torch.float32"
    )
    assert reconciled["chain_entry_cast"].startswith("float64->float32")
    assert (
        rec.reconcile_precision("single", _amp()).provenance()["reconciled"]["chain_entry_cast"]
        is None
    )


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="allowed"):
        rec.reconcile_precision("quad", _amp())


def test_compute_reaches_the_data_plan_the_director_applies() -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    data = DataConfigSchema(precision={"mode": "half"})
    config = types.SimpleNamespace(data=data, optimization=types.SimpleNamespace(precision=_amp()))
    rec.apply_reconciled_precision(config)
    stamp = data_precision.apply_precision(data)
    assert stamp["real"] == "torch.float16" and stamp["compute_real"] == "torch.float32"
    assert data_precision.active_precision().compute == torch.float32


def test_data_only_double_computes_in_float64() -> None:
    data = types.SimpleNamespace(precision=types.SimpleNamespace(mode="double"))
    plan = data_precision.plan_for(data)
    assert plan.compute == torch.float64 and not plan.casts_down_at_entry


def test_double_in_a_training_run_is_served_at_compute() -> None:
    data = types.SimpleNamespace(precision=types.SimpleNamespace(mode="double"))
    config = types.SimpleNamespace(data=data, optimization=types.SimpleNamespace(precision=_amp()))
    rec.apply_reconciled_precision(config)
    plan = data_precision.plan_for(data)
    assert plan.casts_down_at_entry
    assert (
        plan.served(torch.float64) == torch.float32
        and plan.served(torch.complex128) == torch.complex64
    )
    assert plan.provenance()["chain_entry_cast"] == "float64->float32, once"


class _StopError(Exception):
    pass


def _settings(mode: str) -> TrainingSettings:
    return TrainingSettings(
        model={},
        logging={},
        optimization={"precision": {"enabled": True, "dtype": "bfloat16"}},
        data={"precision": {"mode": mode}},
        training={"training_mode": "reconstruction"},
    )


def test_the_training_pipeline_reconciles_before_anything_is_built(monkeypatch) -> None:
    from spectramr.infrastructure.logging import provenance

    seen = {}

    def _stop(*_a, **_k):
        seen["record"] = rec.active_reconciled()
        raise _StopError

    monkeypatch.setattr(provenance, "log_startup_summary", _stop)
    with pytest.raises(_StopError):
        train_mod.run_training_pipeline(_settings("half"))
    record = seen["record"]
    assert record.data_mode == "half" and record.amp_dtype == "bf16"
    assert record.provenance()["reconciled"]["compute_real"] == "torch.float32"


def test_the_training_pipeline_reconciles_double_with_its_entry_cast(monkeypatch) -> None:
    from spectramr.infrastructure.logging import provenance

    seen = {}

    def _stop(*_a, **_k):
        seen["record"] = rec.active_reconciled()
        raise _StopError

    monkeypatch.setattr(provenance, "log_startup_summary", _stop)
    with pytest.raises(_StopError):
        train_mod.run_training_pipeline(_settings("double"))
    assert seen["record"].chain_entry_cast is not None


def test_the_training_pipeline_refuses_half_with_unnormalized_kspace() -> None:
    settings = TrainingSettings(
        model={},
        logging={},
        optimization={},
        data={"precision": {"mode": "half"}, "domain": {"output": "kspace"}},
        training={"training_mode": "reconstruction"},
    )
    with pytest.raises(ValueError, match="enable_kspace_normalization"):
        train_mod.run_training_pipeline(settings)


@pytest.mark.parametrize(
    ("mode", "output", "normalized", "raises"),
    [
        ("half", "kspace", False, True),
        ("half", "kspace", True, False),
        ("half", "image", False, False),
        ("single", "kspace", False, False),
    ],
)
def test_half_refuses_only_unnormalized_served_kspace(mode, output, normalized, raises) -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    data = DataConfigSchema(
        precision={"mode": mode},
        domain={"output": output},
        processing={"enable_kspace_normalization": normalized},
    )
    if raises:
        with pytest.raises(ValueError, match="mode='single'"):
            data_precision.plan_for(data)
    else:
        plan = data_precision.plan_for(data)
        assert plan.mode == mode
        if mode == "half":  # what the chain exit and the device hook read
            assert plan.kspace_normalized is normalized
            pairs = {"input", "target"} if output == "kspace" else set()
            assert plan.served_complex == {"kspace", "masked_kspace"} | pairs


def test_a_training_run_leaves_no_declaration_behind(monkeypatch) -> None:
    """The declared compute dtype is process-wide; a later data-only build must not inherit it."""
    from spectramr.infrastructure.logging import provenance

    seen = {}

    def _stop(*_a, **_k):
        seen["compute"] = data_precision.declared_compute()
        raise _StopError

    monkeypatch.setattr(provenance, "log_startup_summary", _stop)
    with pytest.raises(_StopError):
        train_mod.run_training_pipeline(_settings("single"))
    assert seen["compute"] == torch.float32
    assert data_precision.declared_compute() is None and rec.active_reconciled() is None


def test_the_run_scope_keeps_the_phases_visible_to_the_source_pins() -> None:
    """The scope wraps the phase calls in place; a helper would hide them from ``pipeline_source``."""
    from tests.fixtures.pipeline_source import function_source, pipeline_source

    assert "with scoped_to_run():" in function_source("run_training_pipeline")
    assert "apply_reconciled_precision(config)" in pipeline_source()
