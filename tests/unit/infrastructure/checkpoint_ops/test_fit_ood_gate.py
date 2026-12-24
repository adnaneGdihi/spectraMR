"""SPEC-LIFECYCLE-001 U2: ``fit_ood_gate`` fits the gate on the calibration loader and the predict reader reads it back."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
from spectramr.infrastructure.checkpoint_ops import fit_ood_gate as op
from spectramr.infrastructure.checkpoint_ops import registry
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.manifest import check_sections
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.manifest_stub import stub_manifest
from tests.unit.infrastructure.checkpoint_ops._calibration_support import v1_manifest


class _KSpace(nn.Module):
    """Predicts ``scale * y``: the residual ratio of every volume is ``|scale - 1|``."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.9))

    def forward(self, x):
        return self.scale * x


def _batches(n_volumes: int, slices: int = 2):
    g = torch.Generator().manual_seed(0)
    for v in range(n_volumes):
        for _ in range(slices):
            y = torch.randn(1, 2, 4, 4, dtype=torch.complex64, generator=g) * (1 + 0.05 * v)
            yield {"input": y, "measured_kspace": y, "mask": torch.ones(1, 1, 4, 4),
                   "sensitivity_complex": torch.ones_like(y), "measurement_grid": torch.zeros(1),
                   "file_id": [f"vol{v:02d}"]}  # fmt: skip


def _source(model: nn.Module, *, signature="sig"):
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    meta = build_meta(role="step", reason="periodic", epoch=1, step=1, fmt="pt",
                      topology={"world_size": 1, "parallel_strategy": "none"}, manifest=manifest,
                      transform_signature=signature)  # fmt: skip
    return {"meta": meta, "models": {"generator": model.state_dict()}}


def _ctx(n_volumes=12, sources=1, **block):
    model = _KSpace()
    settings = SimpleNamespace(
        data=SimpleNamespace(source=SimpleNamespace(calibration_index_path=__file__)),
        undersampling=SimpleNamespace(base_acceleration=4.0, acceleration_type="cartesian"),
    )
    return OperationContext(
        sources=[_source(model)] * sources, config=op.FitOODGateConfig(**block),
        loaders={"calibration": list(_batches(n_volumes))}, device="cpu", model=model,
        load_weights=lambda i, part: None, settings=settings,
    )  # fmt: skip


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("fit_ood_gate")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True  # ruling 6d.1


def test_an_ema_part_with_no_lifecycle_record_is_the_part_the_weights_come_from():
    ctx = _ctx()
    loaded = []
    object.__setattr__(ctx, "load_weights", lambda i, part: loaded.append(part))
    object.__setattr__(ctx, "sources", [{**ctx.sources[0], "ema": {"w": torch.zeros(1)}}])
    op.FitOODGate().run(ctx)
    assert loaded == ["ema"]


def test_read_gate_state_reads_the_section_and_tables_in_one_pass(tmp_path, monkeypatch):
    from spectramr.infrastructure.checkpointing import restore

    result = op.FitOODGate().run(_ctx())
    path = tmp_path / "gated.pt"
    result.state["meta"]["manifest"]["lifecycle"]["history"] = ["fit_ood_gate"]  # the runner stamps this
    codecs.write(path, result.state)
    reads = []
    real = codecs.read
    monkeypatch.setattr(restore.codecs, "read", lambda p: reads.append(p) or real(p))
    section, tables = restore.read_gate_state(path, "fit_ood_gate")
    assert len(reads) == 1 and section["n"] == 12 and "scores/__marginal__" in tables


@pytest.mark.parametrize(
    "block",
    [{"score": "other"}, {"aggregation": "max"},
     {"groups": {"by": "field_strength", "bins": {"a": (0.0, 9.0)}}}],
)  # fmt: skip
def test_an_unwired_knob_raises(block):
    with pytest.raises(ConfigurationError):
        op.FitOODGate().run(_ctx(**block))


def test_run_adds_ops_part_and_a_manifest_section_the_schema_accepts():
    ctx = _ctx()
    result = op.FitOODGate().run(ctx)
    section = result.state["meta"]["manifest"]["calibration"]
    check_sections(result.state["meta"]["manifest"], source="t")
    assert set(result.state["ops"]["fit_ood_gate"]) == {"scores/__marginal__"}
    assert section["weights_sha256"] == checksum_parameters(ctx.model, list(ctx.model.state_dict()))
    assert section["n"] == result.report.num_volumes == 12 and section["groups"] == {}
    scores = result.state["ops"]["fit_ood_gate"]["scores/__marginal__"]
    assert torch.allclose(scores, torch.full((12,), 0.1, dtype=torch.float64), atol=1e-6)


def test_a_calibration_set_below_the_size_floor_raises():
    with pytest.raises(ValueError, match="at least"):
        op.FitOODGate().run(_ctx(n_volumes=3))


def test_a_source_without_a_transform_signature_raises():
    ctx = _ctx()
    object.__setattr__(ctx, "sources", [_source(ctx.model, signature="")])
    with pytest.raises(ConfigurationError, match="transform_signature"):
        op.FitOODGate().run(ctx)


def test_the_written_gate_is_the_one_the_predict_reader_rebuilds(tmp_path):
    ctx = _ctx()
    result = op.FitOODGate().run(ctx)
    state = {**result.state, "meta": {**result.state["meta"]}}
    manifest = state["meta"]["manifest"]
    state["meta"]["manifest"] = {
        **manifest,
        "lifecycle": {**manifest["lifecycle"], "history": ["fit_ood_gate"]},
    }
    path = tmp_path / "gated.pt"
    codecs.write(path, state)
    from spectramr.infrastructure.checkpointing.restore import (
        read_calibration_section,
        read_ops_tensors,
    )

    gate = ConformalOODGate.from_manifest(
        read_calibration_section(path), read_ops_tensors(path, "fit_ood_gate")
    )
    assert gate.decide("v", 0.1, None).verdict == "accept"
    assert gate.decide("v", 5.0, None).verdict == "reject"
    with pytest.raises(Exception, match="no ops"):
        read_ops_tensors(path, "other")


def test_a_calibration_manifest_sharing_a_subject_with_train_raises(tmp_path):
    from spectramr.data.splits.split_guard import SplitLeakError
    from spectramr.infrastructure.builders.directors.test_split import verified_calibration_split

    paths = {}
    for key in ("index_path", "calibration_index_path"):
        paths[key] = v1_manifest(tmp_path, key, "sub-01")
    settings = SimpleNamespace(
        data=SimpleNamespace(dataset_type="fastmri", source=SimpleNamespace(**paths))
    )
    with pytest.raises(SplitLeakError, match="sub-01"):
        verified_calibration_split(settings)


def test_an_unknown_loader_name_is_refused():
    from spectramr.infrastructure.checkpoint_ops.runner_io import build_loaders

    with pytest.raises(ValueError, match="known:"):
        build_loaders(("bogus",), None, "x")


def test_reachable_from_a_cold_import_of_the_package_alone():
    import subprocess
    import sys

    code = (
        "import spectramr.infrastructure.checkpoint_ops as c;"
        "print('fit_ood_gate' in c.registry.CHECKPOINT_OPS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_full_loop_through_the_runner_then_load_ood_gate(tmp_path, monkeypatch):
    from spectramr.config.schemas.ood_gate import OODGatePredictConfig
    from spectramr.infrastructure.checkpoint_ops import runner, runner_io
    from spectramr.pipelines import infer_gate

    ctx = _ctx()
    ckpt = tmp_path / "run" / "checkpoints" / "step_00000001.pt"
    ckpt.parent.mkdir(parents=True)
    state = _source(ctx.model)
    state["meta"]["manifest"]["lifecycle"]["history"] = []
    codecs.write(ckpt, state)
    monkeypatch.setattr(runner_io, "load_settings", lambda *a, **k: ctx.settings)
    monkeypatch.setattr(runner_io, "build_model_and_loaders", lambda *a, **k: (ctx.model, ctx.loaders))
    monkeypatch.setattr(runner, "_refuse_config_witnesses", lambda raw, entry: [])
    monkeypatch.setattr(runner, "_refuse_settings_witnesses", lambda raw, entry, settings: [])
    yaml_path = tmp_path / "gate.yaml"
    yaml_path.write_text(f"operation: fit_ood_gate\nsources: [{ckpt}]\ndevice: cpu\n")
    result = runner.run_operation(yaml_path)
    out = ckpt.parent.parent / "operations" / "fit_ood_gate" / "checkpoints" / ckpt.name
    assert out.exists() and result.report.num_volumes == 12

    monkeypatch.setattr(infer_gate, "declared_input_sampling", lambda config: "retrospective")
    config = SimpleNamespace(
        certification=SimpleNamespace(ood_gate=OODGatePredictConfig(on_reject="abstain"))
    )
    runtime = infer_gate.load_ood_gate(config, out, ctx.model, "sig")
    assert runtime is not None
    with pytest.raises(ConfigurationError, match="weights_sha256"):
        infer_gate.load_ood_gate(config, out, nn.Linear(1, 1), "sig")
