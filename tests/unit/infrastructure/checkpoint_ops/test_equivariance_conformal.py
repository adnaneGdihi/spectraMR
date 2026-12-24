"""SPEC-LIFECYCLE-001 U2: the equivariance certificate as an operation reproduces the golden exactly."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.equivariance_conformal_op import EquivarianceConformalOpConfig
from spectramr.infrastructure.checkpoint_ops import equivariance_conformal as op
from spectramr.infrastructure.checkpoint_ops import registry
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.equivariance_cohort import KNOBS, RAMP, equivariance_loader
from tests.fixtures.golden_io import GOLDEN_ROOT
from tests.fixtures.manifest_stub import stub_manifest
from tests.unit.infrastructure.checkpoint_ops._calibration_support import settings_with_manifests

pytestmark = pytest.mark.unit


class _Ramp(nn.Module):
    """``y -> y * ramp``: the fixed operator of the golden; one parameter for the weight round trip."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(()), requires_grad=False)

    def forward(self, y, csm=None):
        return y * RAMP * self.w


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _source(model: nn.Module) -> dict:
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
    return {"meta": meta, "models": {"generator": model.state_dict()}}


def _ctx(split: str = "within_sample", **block) -> OperationContext:
    model = _Ramp()
    source = SimpleNamespace(calibration_index_path=__file__, test_index_path=__file__)
    loaders = {"calibration": equivariance_loader(0)}
    if split == "held_out":
        loaders["test"] = equivariance_loader(1)
    return OperationContext(
        sources=[_source(model)],
        config=EquivarianceConformalOpConfig(**{**KNOBS, "exchangeability_split": split, **block}),
        loaders=loaders,
        device="cpu",
        model=model,
        load_weights=lambda i, part: None,
        settings=SimpleNamespace(data=SimpleNamespace(source=source)),
    )


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("equivariance_conformal")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True
    assert set(entry.required_witnesses) == {
        "operation_declaration_resolves",
        "calibration_split_disjoint",
    }


def test_the_test_loader_is_declared_only_for_the_held_out_split():
    entry = registry.get_checkpoint_op("equivariance_conformal")
    within = registry.entry_for_block(entry, _ctx().config)
    held_out = registry.entry_for_block(entry, _ctx("held_out").config)
    assert within.loaders == ("calibration",) and held_out.loaders == ("calibration", "test")


@pytest.mark.parametrize("split", ["within_sample", "held_out"])
def test_the_operation_reproduces_the_characterisation_golden_exactly(split):
    golden = json.loads((GOLDEN_ROOT / "calibration" / f"equivariance_{split}.json").read_text())
    result = op.EquivarianceConformal().run(_ctx(split))
    assert json.dumps(result.report.certificate, sort_keys=True) == json.dumps(
        golden, sort_keys=True
    )


def test_the_certificate_and_its_provenance_land_in_the_manifest_and_the_quantile_in_ops():
    state = op.EquivarianceConformal().run(_ctx("held_out")).state
    entry = state["meta"]["manifest"]["certificates"]["equivariance_conformal"]
    provenance = entry.pop("provenance")
    assert provenance["seed"] == 0 and provenance["weight_part"] == "generator"
    assert provenance["weights_sha256"] and provenance["calibration_manifest_sha256"]
    assert provenance["test_manifest_sha256"]
    quantile = state["ops"]["equivariance_conformal"]["quantile"]
    assert quantile.dtype == torch.float64 and float(quantile) == entry["quantile"]
    assert "calibration" not in state["meta"]["manifest"]


def test_a_within_sample_run_stamps_no_test_manifest():
    state = op.EquivarianceConformal().run(_ctx()).state
    entry = state["meta"]["manifest"]["certificates"]["equivariance_conformal"]
    assert entry["provenance"]["test_manifest_sha256"] is None


def test_the_generator_part_is_loaded():
    ctx = _ctx()
    loaded = []
    object.__setattr__(ctx, "load_weights", lambda i, part: loaded.append(part))
    op.EquivarianceConformal().run(ctx)
    assert loaded == ["generator"]


def test_a_held_out_run_without_a_test_loader_raises():
    ctx = _ctx("held_out")
    object.__setattr__(ctx, "loaders", {"calibration": equivariance_loader(0)})
    with pytest.raises(ValueError, match="held-out test loader"):
        op.EquivarianceConformal().run(ctx)


def test_the_output_round_trips_through_the_codec(tmp_path):
    from spectramr.infrastructure.checkpoint_ops import runner_io

    ctx = _ctx()
    entry = registry.get_checkpoint_op("equivariance_conformal")
    produced = op.EquivarianceConformal().run(ctx).state
    out = tmp_path / "run" / "operations" / "x" / "checkpoints" / "step.pt"
    out.parent.mkdir(parents=True)
    src = tmp_path / "src.pt"
    codecs.write(src, ctx.sources[0])
    codecs.write(out, runner_io.stamp_output(entry, produced, ctx.sources, [src], out))
    back = codecs.read(out)
    assert "equivariance_conformal" in back["meta"]["manifest"]["certificates"]
    assert "quantile" in back["ops"]["equivariance_conformal"]


def test_reachable_from_a_cold_import_of_the_package_alone():
    import subprocess
    import sys

    code = (
        "import spectramr.infrastructure.checkpoint_ops as c;"
        "print('equivariance_conformal' in c.registry.CHECKPOINT_OPS)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


@pytest.mark.parametrize("split", ["within_sample", "held_out"])
def test_a_full_loop_through_the_runner_with_the_real_witnesses(split, tmp_path, monkeypatch):
    from spectramr.infrastructure.checkpoint_ops import runner, runner_io

    ctx = _ctx(split)
    ckpt = tmp_path / "run" / "checkpoints" / "step_00000001.pt"
    ckpt.parent.mkdir(parents=True)
    codecs.write(ckpt, _source(ctx.model))
    seen = []

    def build(entry, settings, device):
        seen.append(entry.loaders)
        return ctx.model, ctx.loaders

    settings = settings_with_manifests(tmp_path)
    monkeypatch.setattr(runner_io, "load_settings", lambda e, a, o=None: settings)
    monkeypatch.setattr(runner_io, "build_model_and_loaders", build)
    block = "\n".join(f"  {k}: {v}" for k, v in {**KNOBS, "exchangeability_split": split}.items())
    data = f"data:\n  source:\n    test_index_path: {__file__}\n" if split == "held_out" else ""
    yaml_path = tmp_path / "eq.yaml"
    yaml_path.write_text(
        f"operation: equivariance_conformal\nsources: [{ckpt}]\ndevice: cpu\n{data}block:\n{block}\n"
    )
    result = runner.run_operation(yaml_path)
    out = ckpt.parent.parent / "operations" / "equivariance_conformal" / "checkpoints" / ckpt.name
    back = codecs.read(out)
    cert = back["meta"]["manifest"]["certificates"]["equivariance_conformal"]
    assert cert["exchangeability_split"] == split
    assert ("n_test" in cert) == (split == "held_out")
    assert seen == [("calibration", "test") if split == "held_out" else ("calibration",)]
    report = json.loads((out.parent.parent / "operation_report.json").read_text())
    assert report["report"]["certificate"] == result.report.certificate


def test_a_test_manifest_is_refused_for_a_within_sample_run(tmp_path):
    from spectramr.infrastructure.checkpoint_ops import runner

    block = "\n".join(f"  {k}: {v}" for k, v in KNOBS.items())
    yaml_path = tmp_path / "eq.yaml"
    yaml_path.write_text(
        "operation: equivariance_conformal\nsources: [x.pt]\n"
        f"data:\n  source:\n    test_index_path: t.json\nblock:\n{block}\n"
    )
    with pytest.raises(ValueError, match="test_index_path"):
        runner.run_operation(yaml_path)
