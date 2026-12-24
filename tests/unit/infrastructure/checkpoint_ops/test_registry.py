"""SPEC-LIFECYCLE-001 X3: registry declarations (green) and registration contract (strict xfail)."""

import subprocess
import sys

import pytest
from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import registry as r
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


class _Cfg(BaseModel):
    pass


def _register(name="op_a", **over):
    kw = {
        "stage": LifecycleStage.CONSOLIDATE,
        "config": _Cfg,
        "report": _Cfg,
        "required_witnesses": ("w",),
    }
    kw.update(over)
    return r.register_checkpoint_op(name, **kw)


def test_only_the_built_in_operations_are_registered_and_entry_is_frozen():
    assert set(r.CHECKPOINT_OPS) == {  # lane C added five built-ins on purpose
        "ema_select", "fisher_diagonal", "mode_connectivity", "soup_greedy", "soup_uniform", "swa",
        "compress_ptq", "prune_static", "fit_ood_gate", "phys_residual_conformal",
        "equivariance_conformal", "r1_conformal", "r2_chd", "dice_risk", "pac_bayes", "pathology_recall",
    }
    entry = r.CheckpointOpEntry("a", object, LifecycleStage.EVALUATE, _Cfg, _Cfg, (), False, ("w",))
    with pytest.raises(AttributeError):
        entry.name = "b"  # type: ignore[misc]
    assert entry.needs_model is False


def test_operation_declarations_are_frozen():
    assert {  # source_paths and read_state were added for swa on purpose
        "sources", "config", "loaders", "device", "model", "load_weights", "settings", "source_paths", "read_state", "forward",
    } == set(
        OperationContext.__dataclass_fields__
    )
    assert tuple(OperationResult.__dataclass_fields__) == ("state", "report")


def test_register_stub_signature_requires_witnesses():
    with pytest.raises(TypeError):
        r.register_checkpoint_op("x", stage=LifecycleStage.EVALUATE, config=_Cfg, report=_Cfg)  # type: ignore[call-arg]


def test_registration_records_the_entry_and_names_the_class():
    @_register("op_x", loaders=("val",), needs_model=True)
    class _X:
        pass

    entry = r.get_checkpoint_op("op_x")
    assert (entry.cls, entry.loaders, entry.needs_model, _X.name) == (_X, ("val",), True, "op_x")


def test_duplicate_name_raises():
    @_register("dup")
    class _A:
        pass

    with pytest.raises(ValueError, match="already registered"):

        @_register("dup")
        class _B:
            pass


def test_unknown_name_raises_listing_registered():
    with pytest.raises(KeyError, match="ema_select"):
        r.get_checkpoint_op("no_such_operation")


def test_stage_must_be_a_lifecycle_stage():
    with pytest.raises(TypeError):
        _register("bad_stage", stage="consolidate")


def test_config_and_report_must_be_base_models():
    with pytest.raises(TypeError):
        _register("bad_cfg", config=dict)
    with pytest.raises(TypeError):
        _register("bad_rep", report=dict)


def test_empty_required_witnesses_raises():
    with pytest.raises(ValueError):
        _register("no_witness", required_witnesses=())


def test_max_sources_must_be_a_positive_int():
    with pytest.raises(ValueError, match="max_sources"):

        @_register("bad_arity")
        class _C:
            max_sources = 0


def test_ema_select_is_registered_and_reachable_from_a_cold_import_of_the_package():
    code = (
        "import spectramr.infrastructure.checkpoint_ops.registry as r;"
        "print('ema_select' in r.CHECKPOINT_OPS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["True"]


def test_the_other_prototypes_stay_unregistered_and_unimported_by_the_package():
    code = (
        "import spectramr.infrastructure.checkpoint_ops as p, sys;"
        "print(any('_prototypes' in m for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False"]


def test_an_operation_may_declare_the_loaders_its_block_needs():
    class _Op:
        @staticmethod
        def loaders_for(block):
            return ("calibration", "test")

    entry = r.CheckpointOpEntry("a", _Op, LifecycleStage.CALIBRATE, _Cfg, _Cfg, ("calibration",), False, ("w",))
    plain = r.CheckpointOpEntry("b", object, LifecycleStage.CALIBRATE, _Cfg, _Cfg, ("calibration",), False, ("w",))
    assert r.entry_for_block(entry, _Cfg()).loaders == ("calibration", "test")
    assert r.entry_for_block(plain, _Cfg()) is plain
