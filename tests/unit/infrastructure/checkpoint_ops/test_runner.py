"""SPEC-LIFECYCLE-001 X3: the operation runner owns IO, the device and the manifest record."""

import ast
import copy
import dataclasses
import inspect
import json

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core import compute_device
from spectramr.infrastructure.checkpoint_ops import runner
from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.runner import EvaluateMutatedModelsError
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.frozen_guard import NoOpStageError
from spectramr.infrastructure.validation.witness.gate import WitnessGateError
from spectramr.infrastructure.validation.witness.registry import (
    Applicability,
    Severity,
    Stage,
    Subject,
    Tier,
    Witness,
    WitnessVerdict,
    get_witness_registry,
)

from ._runner_support import op_yaml, register, write_checkpoint


def _noop(state):
    return state


def _with_ops(state):
    return {**state, "ops": {"adds_ops": {"x": __import__("torch").ones(1)}}}


def _ops_named(name):
    return lambda state: {**state, "ops": {name: {"x": __import__("torch").ones(1)}}}


def _mutate_models(state):
    models = copy.deepcopy(state["models"])
    models["generator"]["weight"] = models["generator"]["weight"] + 1
    return {**state, "models": models}


def test_runner_has_no_hand_rolled_device_choice():
    src = inspect.getsource(runner)
    assert "is_available" not in src
    assert not any(isinstance(n, ast.Constant) and n.value == "cuda" for n in ast.walk(ast.parse(src)))


def test_single_source_operation_with_two_sources_raises_before_any_io(tmp_path):
    path = tmp_path / "op.yaml"
    path.write_text("operation: ema_select\nsources: [a.pt, b.pt]\nblock: {selection: {metric: mse}}\n")
    with pytest.raises(ValueError, match="at most 1 source"):
        runner.run_operation(path)


def test_output_identical_to_input_without_a_new_record_raises(tmp_path):
    register("noop_plant", LifecycleStage.CONSOLIDATE, _noop)
    src = write_checkpoint(tmp_path)
    with pytest.raises(NoOpStageError):
        runner.run_operation(op_yaml(tmp_path, "noop_plant", src))
    assert not (src.parents[1] / "operations").exists()


def test_a_new_ops_entry_is_a_record_and_the_output_names_its_parent(tmp_path):
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    src = write_checkpoint(tmp_path)
    runner.run_operation(op_yaml(tmp_path, "adds_ops", src))
    out = codecs.read(src.parents[1] / "operations" / "adds_ops" / "checkpoints" / src.name)
    life = out["meta"]["manifest"]["lifecycle"]
    assert (life["stage"], life["operation"], life["history"]) == ("consolidate", "adds_ops", ["adds_ops"])
    assert [p["run_id"] for p in life["parents"]] == ["r1"] and len(life["parents"][0]["file_sha256"]) == 64
    assert (src.parents[1] / "operations" / "adds_ops" / "operation_report.json").is_file()


def test_injected_source_and_run_dir_place_the_output_where_checkpoint_from_resolves(tmp_path):
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    src = write_checkpoint(tmp_path)
    path = tmp_path / "op.yaml"
    path.write_text("operation: adds_ops\ndevice: cpu\nsources: [/nowhere/step_00000001.pt]\n")
    arm = tmp_path / "arm"
    runner.run_operation(path, sources=[src], run_dir=arm)
    assert codecs.read(arm / "checkpoints" / src.name)["meta"]["manifest"]["lifecycle"]["parents"]
    with pytest.raises(ValueError, match="both name the output"):
        runner.run_operation(op_yaml(tmp_path, "adds_ops", src, "output: x.pt\n"), run_dir=arm)


def test_evaluate_stage_output_leaves_models_byte_identical(tmp_path):
    register("evaluate_mutating_plant", LifecycleStage.EVALUATE, _mutate_models)
    with pytest.raises(EvaluateMutatedModelsError):
        runner.run_operation(op_yaml(tmp_path, "evaluate_mutating_plant", write_checkpoint(tmp_path)))


def _plant_witness(name, fn, *, tiers=(Tier.T0,), subjects=(Subject.CONFIG,)):
    reg = get_witness_registry()
    reg.register(
        Witness(
            name=name, fn=fn, category="t", stage=Stage.DECLARE, tiers=frozenset(tiers),
            subjects=frozenset(subjects), applicability=Applicability(kinds=frozenset({"operation"})),
        )
    )  # fmt: skip
    return reg


def _run_requiring(tmp_path, op_name, witness, fn, **plant):
    reg = _plant_witness(witness, fn, **plant)
    try:
        register(op_name, LifecycleStage.CONSOLIDATE, _ops_named(op_name), witnesses=(witness,))
        return runner.run_operation(op_yaml(tmp_path, op_name, write_checkpoint(tmp_path)))
    finally:
        reg._witnesses.pop(witness, None)


def _verdict(name, passed, severity=Severity.ERROR):
    return WitnessVerdict(name, passed, "planted", severity)


def test_a_required_witness_that_reports_an_error_blocks_the_run(tmp_path):
    with pytest.raises(WitnessGateError, match="planted"):
        _run_requiring(tmp_path, "err_plant", "plant_err", lambda s: _verdict("plant_err", False))


def test_a_required_witness_that_crashes_blocks_the_run(tmp_path):
    def boom(_s):
        raise RuntimeError("detector crashed")

    with pytest.raises(WitnessGateError, match="detector crashed"):
        _run_requiring(tmp_path, "crash_plant", "plant_crash", boom)


def test_a_required_witness_that_fails_below_error_severity_still_blocks(tmp_path):
    fn = lambda s: _verdict("plant_fail", False, Severity.WARNING)  # noqa: E731
    with pytest.raises(WitnessGateError, match="planted"):
        _run_requiring(tmp_path, "fail_plant", "plant_fail", fn)


def test_a_required_witness_that_never_ran_blocks_the_run(tmp_path):
    # T2 is not a tier the runner requests, so the witness is never scheduled and yields no verdict.
    fn = lambda s: _verdict("plant_unrun", True)  # noqa: E731
    with pytest.raises(WitnessGateError, match=r"'plant_unrun' did not run"):
        _run_requiring(tmp_path, "unrun_plant", "plant_unrun", fn, tiers=(Tier.T2,))


def test_a_required_witness_that_is_not_registered_blocks_the_run(tmp_path):
    register("ghost_plant", LifecycleStage.CONSOLIDATE, _with_ops, witnesses=("no_such_witness",))
    with pytest.raises(WitnessGateError, match=r"'no_such_witness' did not run"):
        runner.run_operation(op_yaml(tmp_path, "ghost_plant", write_checkpoint(tmp_path)))


def test_a_required_witness_that_passes_lets_the_run_through_and_is_reported(tmp_path):
    result = _run_requiring(tmp_path, "ok_plant", "plant_ok", lambda s: _verdict("plant_ok", True))
    assert "ok_plant" in result.state["ops"]
    report = json.loads(next(tmp_path.rglob("operation_report.json")).read_text())
    assert {"witness": "plant_ok", "passed": True, "message": "planted"} in report["witnesses"]


class _FakeSettings:
    pass


def _settings_entry(tmp_path, name, witness):
    register(name, LifecycleStage.CONSOLIDATE, _with_ops, witnesses=(witness,))
    return dataclasses.replace(get_checkpoint_op(name), loaders=("calibration",))


def test_a_required_settings_witness_runs_once_the_runner_holds_the_settings(tmp_path):
    seen = []

    def reads_settings(s):
        seen.append(s.settings)
        return _verdict("plant_settings", True)

    reg = _plant_witness("plant_settings", reads_settings, tiers=(Tier.T1,), subjects=(Subject.SETTINGS,))
    try:
        entry = _settings_entry(tmp_path, "settings_ok_plant", "plant_settings")
        settings = _FakeSettings()
        raw = {"operation": "x"}
        assert "plant_settings" not in {r["witness"] for r in runner._refuse_config_witnesses(raw, entry)}
        records = runner._refuse_settings_witnesses(raw, entry, settings)
        assert [r["witness"] for r in records] == ["plant_settings"]
        assert seen == [settings]
    finally:
        reg._witnesses.pop("plant_settings", None)


def test_a_required_settings_witness_with_no_settings_did_not_run(tmp_path):
    reg = _plant_witness("plant_nosettings", lambda s: _verdict("plant_nosettings", True),
                         tiers=(Tier.T1,), subjects=(Subject.SETTINGS,))  # fmt: skip
    try:
        register("nosettings_plant", LifecycleStage.CONSOLIDATE, _with_ops, witnesses=("plant_nosettings",))
        with pytest.raises(WitnessGateError, match=r"'plant_nosettings' did not run"):
            runner.run_operation(op_yaml(tmp_path, "nosettings_plant", write_checkpoint(tmp_path)))
    finally:
        reg._witnesses.pop("plant_nosettings", None)


def test_a_failing_settings_witness_blocks_before_anything_is_built(tmp_path):
    reg = _plant_witness("plant_leak", lambda s: _verdict("plant_leak", False),
                         tiers=(Tier.T1,), subjects=(Subject.SETTINGS,))  # fmt: skip
    try:
        entry = _settings_entry(tmp_path, "settings_leak_plant", "plant_leak")
        with pytest.raises(WitnessGateError, match="planted"):
            runner._refuse_settings_witnesses({"operation": "x"}, entry, _FakeSettings())
    finally:
        reg._witnesses.pop("plant_leak", None)


def test_device_resolves_through_compute_device_by_attribute(tmp_path, monkeypatch):
    calls = []
    real = compute_device.resolve_torch_device
    monkeypatch.setattr(
        compute_device, "resolve_torch_device", lambda *a, **k: calls.append(k) or real(*a, **k)
    )
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    runner.run_operation(op_yaml(tmp_path, "adds_ops", write_checkpoint(tmp_path)))
    assert [c["pipeline"] for c in calls] == ["checkpoint_op"]


def test_a_cpu_run_is_refused_without_the_user_dictating_it(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.delenv("FORCE_CPU", raising=False)
    monkeypatch.delenv("SPECTRAMR_DEVICE", raising=False)
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    path = tmp_path / "op.yaml"
    path.write_text(f"operation: adds_ops\nsources: [{write_checkpoint(tmp_path)}]\n")
    with pytest.raises(compute_device.AcceleratorRequiredError):
        runner.run_operation(path)


def test_execution_keys_of_a_campaign_array_are_not_part_of_an_operation_yaml(tmp_path):
    with pytest.raises(ValidationError, match="execution"):
        runner.run_operation(op_yaml(tmp_path, "ema_select", tmp_path / "a.pt", "execution: array\n"))


def test_unread_data_overrides_are_refused(tmp_path):
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    with pytest.raises(ValueError, match="data"):
        runner.run_operation(op_yaml(tmp_path, "adds_ops", tmp_path / "a.pt", "data: {split: x}\n"))


def test_a_data_override_no_declared_loader_reads_is_refused_before_any_file_is_read(tmp_path):
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    extra = "data: {source: {calibration_index_path: x.json}}\n"
    with pytest.raises(ValueError, match="read by none"):
        runner.run_operation(op_yaml(tmp_path, "adds_ops", tmp_path / "missing.pt", extra))


def test_an_applied_data_override_is_stamped_in_the_report(tmp_path, monkeypatch):
    from dataclasses import replace

    from spectramr.infrastructure.checkpoint_ops import registry, runner_io

    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    registry.CHECKPOINT_OPS["adds_ops"] = replace(
        registry.CHECKPOINT_OPS["adds_ops"], loaders=("calibration",)
    )
    seen = []
    monkeypatch.setattr(
        runner_io, "load_settings", lambda e, a, overrides=None: seen.append(overrides)
    )
    src = write_checkpoint(tmp_path)
    extra = "data: {source: {calibration_index_path: c.json}}\n"
    runner.run_operation(op_yaml(tmp_path, "adds_ops", src, extra))
    report = src.parents[1] / "operations" / "adds_ops" / "operation_report.json"
    assert json.loads(report.read_text())["data"] == {"source": {"calibration_index_path": "c.json"}}
    assert seen == [{"calibration_index_path": "c.json"}]


def test_a_model_free_operation_gets_no_model(tmp_path):
    # the throwaway operation asserts ctx.model is None inside run
    register("adds_ops", LifecycleStage.CONSOLIDATE, _with_ops)
    runner.run_operation(op_yaml(tmp_path, "adds_ops", write_checkpoint(tmp_path)))
