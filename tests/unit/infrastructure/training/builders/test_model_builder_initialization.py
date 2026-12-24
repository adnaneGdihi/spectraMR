"""``model.initialization`` fires on the production build path, and every restore wins over it.

The builds go through the real ``ModelBuilder.build_generator`` on a tiny copy of the
complex_unet cohort arm. The director wiring is pinned by source, as ``test_director.py``
pins the compile record, because ``build_environment`` also builds data loaders.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
from pathlib import Path

import torch

from spectramr.accelerator import seed_everything
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.training.builders import director as director_module
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from spectramr.models.blocks.complex_channel_gain import ComplexChannelGain
from tests.fixtures.pipeline_source import pipeline_source
from tests.fixtures.run_state_files import write_run_state
from tests.fixtures.tiny_kspace_settings import tiny_settings

CPU = torch.device("cpu")
KAIMING = {"scheme": "kaiming_normal", "nonlinearity": "relu", "mode": "fan_in"}


def _builder(settings, **kw) -> ModelBuilder:
    seed_everything(42, deterministic=False)
    return ModelBuilder(settings, CPU, **kw).build_generator()


def test_the_scheme_fires_through_build_generator(tmp_path: Path) -> None:
    default = _builder(tiny_settings(tmp_path, "complex_unet"))
    builder = _builder(
        tiny_settings(tmp_path, "complex_unet", initialization=KAIMING), warm_start=True
    )
    builder.build_ema()
    generator = builder.build()["generator"]
    report = builder.initialization

    assert report is not None and report.scheme == "kaiming_normal"
    assert report.reinitialised_numel > 0
    assert report.reinitialised.get("ComplexConv2d", 0) > 0, "only the time MLP was written"
    assert report.resolved["gain"] == 2.0**0.5
    assert report.initial_weights_sha256 != default.initialization.initial_weights_sha256

    gains = [m for m in generator.modules() if isinstance(m, ComplexChannelGain)]
    assert gains and all(torch.count_nonzero(g.proj[1].weight) == 0 for g in gains)

    ema = builder.ema.module
    for (name, p), (_, q) in zip(
        generator.state_dict().items(), ema.state_dict().items(), strict=True
    ):
        assert torch.equal(p, q), f"EMA shadow differs at build: {name}"


def test_default_builds_stamp_a_record_too(tmp_path: Path) -> None:
    report = _builder(tiny_settings(tmp_path, "complex_unet")).initialization
    assert report is not None and report.scheme == "default" and report.reinitialised == {}


def test_a_checkpoint_wins_over_the_scheme(tmp_path: Path) -> None:
    source = _builder(tiny_settings(tmp_path, "complex_unet")).build()["generator"]
    state = {k: v.clone() for k, v in source.state_dict().items()}
    ckpt = write_run_state(tmp_path / "a.safetensors", {"generator": state})

    warm = _builder(
        tiny_settings(
            tmp_path,
            "complex_unet",
            initialization=KAIMING,
            model_fields={"checkpoint_path": str(ckpt)},
        ),
        warm_start=True,
    )
    assert warm.initialization.reinitialised_numel > 0
    loaded = warm.build()["generator"].state_dict()
    for key, value in state.items():
        assert torch.equal(loaded[key], value), key

    plain = _builder(tiny_settings(tmp_path, "complex_unet", initialization=KAIMING))
    model = plain.build()["generator"]
    weights(str(ckpt), "generator", model, policy="exact")
    for key, value in state.items():
        assert torch.equal(model.state_dict()[key], value), key


def test_the_director_passes_the_record_to_the_environment() -> None:
    tree = ast.parse(inspect.getsource(director_module))
    passed = {
        (keyword.arg, ast.unparse(keyword.value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "TrainingEnvironment"
        for keyword in node.keywords
    }
    assert ("initialization", "model_builder.initialization") in passed
    assert "initialization" in {f.name for f in dataclasses.fields(TrainingEnvironment)}


def test_train_stamps_the_record_into_provenance() -> None:
    """The call site stays pinned by source: reaching it at runtime needs build_environment."""
    source = pipeline_source()
    assert 'provenance["initialization"] = initialization_provenance(' in source


def test_the_stamped_record_carries_the_builders_real_report(tmp_path: Path) -> None:
    """The function train calls, run on a real ModelBuilder report rather than a stub."""
    from spectramr.infrastructure.logging.provenance import initialization_provenance

    settings = tiny_settings(tmp_path, "complex_unet", initialization=KAIMING)
    report = _builder(settings).initialization
    record = json.loads(json.dumps(initialization_provenance(settings, report)))

    assert record["declared"] == settings.model.initialization.model_dump(mode="json")
    applied = record["applied"]
    assert applied == json.loads(json.dumps(report.to_dict()))
    assert applied["scheme"] == "kaiming_normal" and applied["reinitialised"]["ComplexConv2d"] > 0
    assert applied["initial_weights_sha256"] == report.initial_weights_sha256
    assert applied["protected"] and applied["unhashed_reason"] is None


def test_an_ema_restore_wins_over_the_scheme(tmp_path: Path) -> None:
    """The shadow a resume restores (resume.py: ``load_shadow_state_dict(join_ema(...))``)."""
    from spectramr.infrastructure.checkpointing import codecs
    from spectramr.infrastructure.checkpointing.capture import join_ema

    saved = _builder(tiny_settings(tmp_path, "complex_unet")).build()["generator"]
    shadow = {k: v.clone() for k, v in saved.state_dict().items()}
    ckpt = write_run_state(tmp_path / "s.safetensors", {"generator": shadow}, ema=shadow)

    builder = _builder(tiny_settings(tmp_path, "complex_unet", initialization=KAIMING))
    builder.build_ema()
    ema = builder.ema
    assert any(not torch.equal(v, ema.module.state_dict()[k]) for k, v in shadow.items())
    ema.load_shadow_state_dict(join_ema(codecs.read(ckpt)["ema"]))
    for key, value in shadow.items():
        assert torch.equal(ema.module.state_dict()[key], value), key
