"""SPEC-LIFECYCLE-001 Q1/Q2/Q7: compress_ptq and prune_static, registered and run."""

import hashlib
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from spectramr.config.schemas.compression import (
    CompressionPruningConfig,
    CompressionQuantizationConfig,
    CompressPTQOpConfig,
    PruneOpConfig,
)
from spectramr.infrastructure.checkpoint_ops import compress as c
from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS
from spectramr.models.quantization.calibrate import NormalizationContractError
from spectramr.models.quantization.export_spec import build_quant_spec
from spectramr.models.quantization.fake_quant import apply_quant_spec

from ._compress_support import NORMALIZED, WithPhysics, context, net, settings, state_of


def _prune(method="l1_global", amount=0.3):
    return PruneOpConfig(pruning=CompressionPruningConfig(method=method, amount=amount))


def _ptq(**quant):
    return CompressPTQOpConfig(quantization=CompressionQuantizationConfig(**quant))


def _weighted(model):
    return [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))]


def _legacy_reference(model, amount):
    """What the retired ModelCompressionPipeline produced: global L1 prune, then per-tensor int8."""
    layers = _weighted(model)
    mags = torch.cat([m.weight.detach().abs().flatten() for m in layers])
    thr = mags.kthvalue(int(amount * mags.numel())).values
    out = []
    for m in layers:
        w = m.weight.detach() * (m.weight.detach().abs() > thr)
        amax = w.abs().amax()
        s = amax / 127 if amax > 0 else torch.ones(())
        out.append(torch.round(w / s).clamp(-127, 127) * s)
    return out


def test_both_operations_are_reachable_from_a_cold_import_of_the_package_alone():
    code = (
        "import spectramr.infrastructure.checkpoint_ops.registry as r;"
        "print(sorted(n for n, e in r.CHECKPOINT_OPS.items() if e.stage.value == 'compress'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "['compress_ptq', 'prune_static']"


def test_registration_declares_the_compress_stage_and_dynamic_calibration_loader():
    assert {CHECKPOINT_OPS[n].stage.value for n in ("compress_ptq", "prune_static")} == {"compress"}
    assert c.CompressPtq.loaders_for(_ptq(method="int8_static")) == ("calibration",)
    assert c.CompressPtq.loaders_for(_ptq(method="int8_weight")) == ()


def test_prune_then_int8_weight_reproduces_the_retired_pipeline_bit_for_bit():
    model = net()
    pruned = c.PruneStatic().run(context(state_of(model), _prune(), net()))
    assert pytest.approx(pruned.report.weight_sparsity, abs=0.01) == 0.3
    quant_model = net()
    ptq = c.CompressPtq().run(
        context(pruned.state, _ptq(method="int8_weight"), quant_model, settings=settings())
    )
    # The child keeps the masked fp32 weights; the scales in ops reproduce the int8 grid on load.
    quant_model.load_state_dict(ptq.state["models"]["generator"])
    spec = build_quant_spec(quant_model, "int8_weight", normalization=None)
    apply_quant_spec(quant_model, spec, ptq.state["ops"]["compress_ptq"])
    layers = _weighted(quant_model)
    for got, want in zip(layers, _legacy_reference(net(), 0.3), strict=True):
        assert torch.equal(got.weight.detach(), want)


def test_the_child_drops_the_ema_shadow_and_releases_the_part_that_was_compressed():
    raw, ema = net(), net()
    with torch.no_grad():
        ema[0].weight.add_(1.0)
    result = c.PruneStatic().run(context(state_of(raw, ema=ema), _prune(), net()))
    assert "ema" not in result.state
    assert result.state["meta"]["manifest"]["lifecycle"]["released_part"] == "generator"
    kept = result.state["models"]["generator"]["0.weight"]
    assert float(kept.abs().max()) > float(
        raw[0].weight.detach().abs().max()
    )  # the shadow, not the raw part


def test_a_second_parent_is_refused():
    state = state_of(net())
    for op, cfg in ((c.PruneStatic, _prune()), (c.CompressPtq, _ptq(method="int8_weight"))):
        with pytest.raises(ValueError, match=r"takes one parent checkpoint, got 2"):
            op().run(context(state, cfg, net(), sources=[state, state], settings=settings()))


def test_static_ptq_stamps_the_sha256_of_the_calibration_index(tmp_path, monkeypatch):
    index = tmp_path / "calibration.json"
    index.write_text('{"files": ["a", "b"]}')
    monkeypatch.setattr(
        c, "collect_ranges", lambda *a, **k: SimpleNamespace(rows={}, batches_used=2)
    )
    ctx = context(
        state_of(net()),
        _ptq(method="int8_static"),
        net(),
        loaders={"calibration": []},
        settings=settings(calibration=index),
    )
    report = c.CompressPtq().run(ctx).report
    assert report.calibration_manifest_sha == hashlib.sha256(index.read_bytes()).hexdigest()


@pytest.mark.parametrize("record", [{}, {"enabled": False}])
def test_ptq_refuses_a_parent_without_the_normalization_contract(record):
    state = state_of(net(), normalization=record)
    with pytest.raises(NormalizationContractError, match="I1 normalized"):
        c.CompressPtq().run(context(state, _ptq(method="int8_weight"), net(), settings=settings()))


def test_physics_modules_are_neither_pruned_nor_quantized_and_are_listed():
    model = WithPhysics()
    pruned = c.PruneStatic().run(context(state_of(model), _prune(), WithPhysics()))
    assert pruned.report.skipped_physics and all(
        n.startswith("dc.") for n in pruned.report.skipped_physics
    )
    assert not any(n.startswith("dc.") for n in pruned.state["ops"]["prune_static"]["masks"])
    ptq = c.CompressPtq().run(
        context(state_of(model), _ptq(method="int8_weight"), WithPhysics(), settings=settings())
    )
    applied = ptq.report.applied
    assert not any(n.startswith("dc.") for n in applied.quantized_layers)
    assert any(
        n.startswith("dc.") and "physics" in why for n, why in applied.unquantized_layers.items()
    )


def test_int8_static_records_ranges_scales_and_the_calibration_manifest(tmp_path):
    index = tmp_path / "calibration.json"
    index.write_text("[]")
    batches = [torch.randn(2, 1, 8, 8) for _ in range(3)]
    cfg = _ptq(method="int8_static", calibration_batches=3)
    result = c.CompressPtq().run(
        context(
            state_of(net()),
            cfg,
            net(),
            loaders={"calibration": batches},
            settings=settings("image", index),
        )
    )
    entry = result.state["ops"]["compress_ptq"]
    assert set(entry) == {"weight_scales", "act_scales", "histograms", "bin_edges"}
    assert (
        set(entry["act_scales"])
        == set(entry["weight_scales"])
        == set(result.report.applied.quantized_layers)
    )
    assert result.report.calibration_batches_used == 3 and len(result.report.per_layer) == 3
    export = result.state["meta"]["manifest"]["export"]
    assert (
        export["quant_method"] == "int8_static"
        and export["calibration_manifest_sha"] != "declared-none"
    )
    assert export["normalization_hash"] and export["pinned_dtype"] == "fp32"
    assert result.report.model_size_mb < result.report.model_size_mb_fp32


def test_int8_static_without_a_declared_calibration_manifest_raises():
    with pytest.raises(ValueError, match="calibration_index_path"):
        loaders = {"calibration": [torch.randn(2, 1, 8, 8)] * 32}
        ctx = context(state_of(net()), _ptq(method="int8_static"), net(), loaders=loaders)
        c.CompressPtq().run(replace(ctx, settings=settings()))


def test_random_pruning_is_seeded_by_the_parents_run_seed():
    first = c.PruneStatic().run(context(state_of(net(), seed=3), _prune("random", 0.4), net()))
    again = c.PruneStatic().run(context(state_of(net(), seed=3), _prune("random", 0.4), net()))
    other = c.PruneStatic().run(context(state_of(net(), seed=4), _prune("random", 0.4), net()))
    masks = lambda r: r.state["ops"]["prune_static"]["masks"]  # noqa: E731
    assert all(torch.equal(masks(first)[k], masks(again)[k]) for k in masks(first))
    assert any(not torch.equal(masks(first)[k], masks(other)[k]) for k in masks(first))
    with pytest.raises(ValueError, match="integer run seed"):
        c.PruneStatic().run(
            context(state_of(net(), seed="defaulted"), _prune("random", 0.4), net())
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"quantization": {"method": "int4_weight"}},
        {"quantization": {"method": "none"}},
        {"quantization": {"method": "int8_weight", "calibration_batches": 8}},
        {"quantization": {"activation_calibrator": "max", "activation_percentile": 99.9}},
        {"precision": {"pinned_dtype": "bf16"}},
        {"bits": 8},
    ],
)
def test_ptq_blocks_refuse_unknown_and_unread_knobs(bad):
    with pytest.raises(ValidationError):
        CompressPTQOpConfig.model_validate(bad)


@pytest.mark.parametrize(
    "bad",
    [{"pruning": {"method": "none", "amount": 0.3}}, {"pruning": {"method": "l1_global"}}, {}],
)
def test_prune_blocks_refuse_missing_and_unknown_methods(bad):
    with pytest.raises(ValidationError):
        PruneOpConfig.model_validate(bad)


def test_the_normalized_record_is_what_the_fixture_declares():
    assert NORMALIZED["enabled"] is True


def test_a_calibration_split_that_cannot_be_verified_is_refused_before_a_loader_is_built():
    from types import SimpleNamespace

    from spectramr.infrastructure.checkpoint_ops import runner_io

    settings = SimpleNamespace(data=SimpleNamespace(source=SimpleNamespace()))
    with pytest.raises(ValueError, match="cannot be verified"):
        runner_io.LOADERS["calibration"].settings(settings)
