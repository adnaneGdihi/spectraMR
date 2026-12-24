"""SPEC-LIFECYCLE-001 U2: the PR-CC certificate as an operation reproduces the characterisation golden exactly."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.phys_residual_op import PhysResidualConformalOpConfig
from spectramr.infrastructure.checkpoint_ops import phys_residual_conformal as op
from spectramr.infrastructure.checkpoint_ops import registry
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.golden_io import GOLDEN_ROOT
from tests.fixtures.manifest_stub import stub_manifest
from tests.fixtures.phys_residual_cohort import (
    ACQUISITION,
    phys_residual_batches,
    phys_residual_params,
)
from tests.unit.infrastructure.checkpoint_ops._calibration_support import settings_with_manifests

pytestmark = pytest.mark.unit

_BLOCK = {
    "alpha": 0.1,
    "tr_ms": ACQUISITION["TR"],
    "te_ms": ACQUISITION["TE"],
    "ti_ms": ACQUISITION["TI"],
    "contrast_type": "spin_echo",
    "stratify_by": "none",
    "calibration_fraction": 0.5,
    "default_b0": 0.3,
    "seed": 0,
}


class _Estimator(nn.Module):
    """A frozen estimator whose 3-channel forward returns a fixed (rho, T1, T2) map."""

    def __init__(self) -> None:
        super().__init__()
        self.params = nn.Parameter(phys_residual_params(), requires_grad=False)

    def forward(self, x):
        return self.params.expand(x.shape[0], -1, -1, -1)


@pytest.fixture(autouse=True)
def _restore_global_state():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


def _source(model: nn.Module, *, ema: bool = False) -> dict:
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    meta = build_meta(
        role="step",
        reason="periodic",
        epoch=1,
        step=1,
        fmt="pt",
        topology={"world_size": 1, "parallel_strategy": "none"},
        manifest=manifest,
    )
    state = {"meta": meta, "models": {"generator": model.state_dict()}}
    if ema:
        state["ema"] = {"generator": model.state_dict(), "num_updates": 1}
    return state


def _ctx(batch_size: int = 1, *, ema: bool = False, **block) -> OperationContext:
    model = _Estimator()
    settings = SimpleNamespace(
        data=SimpleNamespace(source=SimpleNamespace(calibration_index_path=__file__))
    )
    batches = phys_residual_batches(model.params.data, batch_size)
    return OperationContext(
        sources=[_source(model, ema=ema)],
        config=PhysResidualConformalOpConfig(**{**_BLOCK, **block}),
        loaders={"calibration": batches},
        device="cpu",
        model=model,
        load_weights=lambda i, part: None,
        settings=settings,
    )


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("phys_residual_conformal")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True
    assert set(entry.required_witnesses) == {
        "operation_declaration_resolves",
        "calibration_split_disjoint",
    }


@pytest.mark.parametrize("batch_size", [1, 4])
def test_the_operation_reproduces_the_characterisation_golden_exactly(batch_size):
    golden = json.loads(
        (GOLDEN_ROOT / "calibration" / f"phys_residual_bs{batch_size}.json").read_text()
    )
    result = op.PhysResidualConformal().run(_ctx(batch_size))
    assert json.dumps(result.report.certificate, sort_keys=True) == json.dumps(
        golden, sort_keys=True
    )


def test_the_certificate_and_its_provenance_land_in_the_manifest_and_the_quantile_in_ops():
    ctx = _ctx()
    state = op.PhysResidualConformal().run(ctx).state
    entry = state["meta"]["manifest"]["certificates"]["phys_residual_conformal"]
    provenance = entry.pop("provenance")
    assert entry == op.PhysResidualConformal().run(ctx).report.certificate
    assert provenance["seed"] == 0 and provenance["default_b0"] == 0.3
    assert provenance["weight_part"] == "generator" and provenance["weights_sha256"]
    quantile = state["ops"]["phys_residual_conformal"]["quantile"]
    assert quantile.dtype == torch.float64 and float(quantile) == entry["quantile"]
    assert "calibration" not in state["meta"]["manifest"]


def test_the_generator_part_is_loaded_even_when_an_ema_part_exists():
    ctx = _ctx(ema=True)
    loaded = []
    object.__setattr__(ctx, "load_weights", lambda i, part: loaded.append(part))
    op.PhysResidualConformal().run(ctx)
    assert loaded == ["generator"]


def test_a_stratified_run_stamps_one_quantile_tensor_per_field():
    state = op.PhysResidualConformal().run(_ctx(stratify_by="b0")).state
    assert "per_field_quantile/0.3" in state["ops"]["phys_residual_conformal"]


def test_a_model_that_is_not_a_parameter_estimator_raises():
    ctx = _ctx()
    object.__setattr__(ctx, "model", nn.Conv2d(1, 2, 1))
    object.__setattr__(
        ctx, "loaders", {"calibration": phys_residual_batches(phys_residual_params(), 1)}
    )
    with pytest.raises(ValueError, match="parameter maps"):
        op.PhysResidualConformal().run(ctx)


def test_the_output_round_trips_through_the_codec(tmp_path):
    from spectramr.infrastructure.checkpoint_ops import runner_io

    ctx = _ctx()
    entry = registry.get_checkpoint_op("phys_residual_conformal")
    produced = op.PhysResidualConformal().run(ctx).state
    out = tmp_path / "run" / "operations" / "x" / "checkpoints" / "step.pt"
    out.parent.mkdir(parents=True)
    src = tmp_path / "src.pt"
    codecs.write(src, ctx.sources[0])
    stamped = runner_io.stamp_output(entry, produced, ctx.sources, [src], out)
    codecs.write(out, stamped)
    back = codecs.read(out)
    assert "phys_residual_conformal" in back["meta"]["manifest"]["certificates"]
    assert "quantile" in back["ops"]["phys_residual_conformal"]


def test_reachable_from_a_cold_import_of_the_package_alone():
    import subprocess
    import sys

    code = (
        "import spectramr.infrastructure.checkpoint_ops as c;"
        "print('phys_residual_conformal' in c.registry.CHECKPOINT_OPS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_full_loop_through_the_runner_with_the_real_witnesses(tmp_path, monkeypatch):
    from spectramr.infrastructure.checkpoint_ops import runner, runner_io

    ctx = _ctx()
    ckpt = tmp_path / "run" / "checkpoints" / "step_00000001.pt"
    ckpt.parent.mkdir(parents=True)
    state = _source(ctx.model)
    codecs.write(ckpt, state)
    settings = settings_with_manifests(tmp_path)
    monkeypatch.setattr(runner_io, "load_settings", lambda e, a, o=None: settings)
    monkeypatch.setattr(runner_io, "build_model_and_loaders", lambda e, s, d: (ctx.model, ctx.loaders))
    block = "\n".join(f"  {k}: {v}" for k, v in _BLOCK.items())
    yaml_path = tmp_path / "prcc.yaml"
    yaml_path.write_text(
        f"operation: phys_residual_conformal\nsources: [{ckpt}]\ndevice: cpu\nblock:\n{block}\n"
    )
    result = runner.run_operation(yaml_path)
    out = ckpt.parent.parent / "operations" / "phys_residual_conformal" / "checkpoints" / ckpt.name
    back = codecs.read(out)
    assert back["meta"]["manifest"]["certificates"]["phys_residual_conformal"]["n_test"] == 8
    assert back["meta"]["manifest"]["lifecycle"]["history"] == ["phys_residual_conformal"]
    report = json.loads((out.parent.parent / "operation_report.json").read_text())
    assert report["report"]["certificate"] == result.report.certificate
    assert {w["witness"] for w in report["witnesses"]} >= {"operation_declaration_resolves"}


def test_every_required_witness_is_schedulable_on_an_operation_yaml():
    from spectramr.infrastructure.validation.witness.checks.lifecycle_checks import (
        _operation_findings,
    )

    assert [f.message for f in _operation_findings()] == []
