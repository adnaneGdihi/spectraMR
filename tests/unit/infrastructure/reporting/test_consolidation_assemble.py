"""SPEC-LIFECYCLE-001 C6: the report is assembled from a run's operation reports and written by ``generate_report``."""

import json

import pytest
from pydantic import BaseModel

from spectramr.infrastructure.checkpoint_ops import runner, runner_io
from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from spectramr.infrastructure.reporting import consolidation_assemble as ca
from spectramr.infrastructure.reporting import consolidation_report as cr
from spectramr.infrastructure.reporting import generate_report
from tests.fixtures.manifest_stub import stub_manifest
from tests.unit.infrastructure.checkpoint_ops._consolidation_support import (
    batches,
    fine_tuned,
    mlp,
    pretrained,
)


def _tiny_swa_run(tmp_path, monkeypatch, *, seed=7):
    """Two step files of one tiny run, then ``swa`` through the real runner on CPU."""
    root = pretrained(0)
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    topology = {"world_size": 1, "parallel_strategy": "none"}
    run = tmp_path / "run"
    for i, model in enumerate([fine_tuned(root, 1), fine_tuned(root, 2)], start=1):
        meta = build_meta(
            role="step",
            reason="periodic",
            epoch=i,
            step=10 * i,
            fmt="pt",
            topology=topology,
            manifest=manifest,
        )
        path = run / "checkpoints" / f"step_{10 * i:08d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        codecs.write(path, {"meta": meta, "models": {"generator": model.state_dict()}})
    (run / "resolved_config.json").write_text(json.dumps({"run": {"seed": seed}}))
    loaders = {"train": batches(seed=2), "val": batches()}
    model = mlp(9)
    monkeypatch.setattr(runner_io, "load_settings", lambda *a, **k: None)
    monkeypatch.setattr(runner_io, "build_model_and_loaders", lambda *a, **k: (model, loaders))
    monkeypatch.setattr(runner_io, "lazy_scoring_forward", lambda settings, m, device: m)
    op = tmp_path / "swa.yaml"
    op.write_text(
        f"operation: swa\nsources: [{path}]\ndevice: cpu\n"
        "block: {last_k: 2, barrier: {max_relative: 0.5}, selection: {metric: mse}}\n"
    )
    runner.run_operation(op)
    return run


def test_the_report_is_assembled_from_a_real_swa_operation_report(tmp_path, monkeypatch):
    run = _tiny_swa_run(tmp_path, monkeypatch)
    report = ca.assemble_consolidation_report(run)
    assert [c.name for c in report.candidates] == ["swa"] and report.selection.winner == "swa"
    assert report.selection.mode == "min" and {r.seed for r in report.rows} == {7}
    assert cr.load_consolidation_report(run) == report
    assert any(
        "seed" in f for f in cr.consolidation_findings(report, declared=("swa",))
    )  # one run is one seed


def test_generate_report_writes_the_consolidation_report_beside_the_run(tmp_path, monkeypatch):
    run = _tiny_swa_run(tmp_path, monkeypatch)
    result = generate_report(run, figures=[], tables_=[], qc_figures=False, html_report=False)
    assert result["consolidation"].candidates[0].name == "swa"
    assert (run / cr.REPORT_NAME).is_file()


def test_a_run_without_consolidate_operations_has_no_report(tmp_path):
    assert ca.assemble_consolidation_report(tmp_path) is None


def test_every_registered_consolidate_report_type_has_an_assembler_row():
    consolidate = {e.report for e in CHECKPOINT_OPS.values() if e.stage.value == "consolidate"}
    assert consolidate <= set(ca.EXTRACTORS)


def test_an_unknown_report_type_raises_instead_of_being_dropped(tmp_path, monkeypatch):
    run = _tiny_swa_run(tmp_path, monkeypatch)

    class Other(BaseModel):
        pass

    rec = ca.read_operation_records(run)[0]
    monkeypatch.setattr(
        ca,
        "read_operation_records",
        lambda _: [ca.OperationRecord("x", Other(), {}, rec.sources, 0)],
    )
    with pytest.raises(ca.UnassembledReportTypeError):
        ca.assemble_consolidation_report(run)


def test_a_missing_seed_raises(tmp_path, monkeypatch):
    run = _tiny_swa_run(tmp_path, monkeypatch)
    (run / "operations" / "swa" / "resolved_config.json").write_text("{}")
    with pytest.raises(ValueError, match=r"run\.seed"):
        ca.assemble_consolidation_report(run)
