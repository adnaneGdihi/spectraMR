"""Tests for the top-level ``spectramr`` CLI parser (:mod:`spectramr.cli.app`).

``build_parser`` was extracted from ``main`` (PR #130 N1) so the full
subcommand parser can be constructed and introspected WITHOUT executing a
command — the seam the ``launch`` verb-compatibility tests rely on.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch as _torch
import yaml as _yaml

from spectramr.cli.app import build_parser, main
from spectramr.cli.commands.predict import predict
from spectramr.config.overrides import apply_overrides
from spectramr.config.schemas.logging import LoggingConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.core.execution_ledger import ExecutionLedger
from spectramr.infrastructure.hpo.dotted_override import apply_dotted_override
from spectramr.models.registry import register_model as _register_model
from tests.fixtures.run_state_files import write_run_state
from tests.unit.config.test_settings import _minimal_config


@pytest.fixture(autouse=True)
def _disarm():
    """Keep the ledger out of neighbouring tests.

    ``_ACTIVE`` is a module-level ContextVar, so a test that arms the ledger
    leaves it armed for everything that runs after it in the same process --
    turning any later ``current() is None`` assertion into an order-dependent
    failure. Mirrors ``tests/unit/models/factories/test_model_factory.py``.
    """
    ExecutionLedger.reset()
    yield
    ExecutionLedger.reset()


def test_build_parser_returns_a_parser_with_subcommands():
    parser = build_parser()
    subact = next(
        a for a in parser._actions if getattr(a, "choices", None) and "train" in a.choices
    )
    # A representative spread of the registered subcommands is present.
    for verb in ("train", "audit", "campaign", "launch", "infer", "report"):
        assert verb in subact.choices


def test_parser_requires_a_subcommand():
    # ``required=True`` on the subparsers: a bare invocation must error out.
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_main_dispatches_via_build_parser(monkeypatch):
    # main() builds its parser through build_parser() and dispatches the
    # resolved handler — patch the parser so no real command runs.
    import argparse

    import spectramr.cli.app as app

    ns = argparse.Namespace(command="x", func=lambda a: 7, verbose=False)
    monkeypatch.setattr(app, "build_parser", lambda: _StubParser(ns))
    assert main(["anything"]) == 7


class _StubParser:
    def __init__(self, ns):
        self._ns = ns

    def parse_args(self, argv=None):
        return self._ns


def test_build_parser_is_pure_and_repeatable():
    # No shared mutable state: building twice yields independent, working parsers.
    p1, p2 = build_parser(), build_parser()
    assert p1 is not p2
    assert p1.parse_args(["train", "--config", "a.yaml"]).command == "train"
    assert p2.parse_args(["train", "--config", "b.yaml"]).config.name == "b.yaml"


# ---------------------------------------------------------------------------
# predict() — rewired onto the SSOT run_inference_pipeline (WS-A A5).
#
# predict previously used the deprecated, config-less InferencePipeline. It now
# delegates to the SAME entry point as ``infer`` and fails loud without a config
# instead of silently falling back to the removed deprecated path (pitfall #9).
# ---------------------------------------------------------------------------
import argparse as _argparse  # noqa: E402
from pathlib import Path as _Path  # noqa: E402


def test_predict_without_config_fails_loud(monkeypatch, caplog):
    """Config-less predict must return a non-zero code and NOT touch the
    deprecated InferencePipeline (no silent fallback)."""

    # If predict ever imports the deprecated pipeline again, blow up the test.
    def _boom(*a, **k):  # pragma: no cover - only fires on regression
        raise AssertionError("predict must not import the deprecated InferencePipeline")

    monkeypatch.setattr("spectramr.pipelines.infer.run_inference_pipeline", _boom, raising=True)

    ns = _argparse.Namespace(
        model=_Path("best.pt"),
        input=_Path("data/"),
        output=_Path("out/"),
        config=None,
        device="cpu",
    )
    rc = predict(ns)
    assert rc == 2
    assert any("requires --config" in r.message for r in caplog.records)


def test_predict_without_config_uses_the_artifact_beside_the_model(monkeypatch, tmp_path):
    """No --config, but the run directory holds resolved_config.json: predict rebuilds
    the settings from its declared block (#1379) and hands them to the pipeline."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    captured = {}

    def _fake_pipeline(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(
        "spectramr.pipelines.infer.run_inference_pipeline", _fake_pipeline, raising=True
    )
    run = tmp_path / "run"
    run.mkdir()
    write_resolved_config(run, TrainingSettings.from_yaml(str(_minimal_config_path())), run_id="t")
    model = run / "best.pt"
    model.write_bytes(b"")
    ns = _argparse.Namespace(
        model=model, input=_Path("data/"), output=_Path("out/"), config=None, device="cpu"
    )
    assert predict(ns) == 0
    assert captured["config_path"] is None
    assert captured["from_yaml"] is False
    assert isinstance(captured["settings"], TrainingSettings)


def test_predict_from_yaml_refuses_to_run_without_a_config(monkeypatch, tmp_path, caplog):
    """--from-yaml with no --config fails loud even when the artifact exists."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    monkeypatch.setattr(
        "spectramr.pipelines.infer.run_inference_pipeline",
        lambda **k: (_ for _ in ()).throw(AssertionError("must not run")),
        raising=True,
    )
    run = tmp_path / "run"
    run.mkdir()
    write_resolved_config(run, TrainingSettings.from_yaml(str(_minimal_config_path())), run_id="t")
    model = run / "best.pt"
    model.write_bytes(b"")
    ns = _argparse.Namespace(
        model=model,
        input=_Path("data/"),
        output=_Path("out/"),
        config=None,
        device="cpu",
        from_yaml=True,
    )
    assert predict(ns) == 2


def _minimal_config_path() -> _Path:
    """A real, loadable TrainingSettings YAML.

    ``predict`` now *loads* the config (``main.begin_inference_run``) instead of
    forwarding the path untouched, so a placeholder filename no longer suffices.
    That this test previously passed with a nonexistent ``run.yaml`` was itself
    the evidence: it asserted "predict forwards the path" and so could not
    detect that predict never read the SSOT it claimed to be driven by.
    """
    return _Path(__file__).resolve().parents[2] / "_fixtures" / "minimal_settings" / "gan.yaml"


def test_predict_with_config_delegates_to_ssot(monkeypatch):
    """With --config, predict forwards to run_inference_pipeline with the
    checkpoint (``--model``) mapped through as ``checkpoint_path``."""
    captured = {}

    def _fake_pipeline(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(
        "spectramr.pipelines.infer.run_inference_pipeline", _fake_pipeline, raising=True
    )

    cfg = _minimal_config_path()
    ns = _argparse.Namespace(
        model=_Path("best.pt"),
        input=_Path("data/"),
        output=_Path("out/"),
        config=cfg,
        device="cpu",
    )
    rc = predict(ns)
    assert rc == 0
    assert captured["config_path"] == cfg
    assert captured["checkpoint_path"] == _Path("best.pt")
    assert captured["input_path"] == _Path("data/")
    assert captured["output_path"] == _Path("out/")
    assert captured["device"] == "cpu"


def test_predict_forwards_the_acceleration_rung(monkeypatch):
    """``--acceleration`` parses and reaches the pipeline (#2883, non-negotiable 8)."""
    from spectramr.cli.app import build_parser

    args = build_parser().parse_args(
        ["predict", "--model", "best.pt", "--input", "data/", "--acceleration", "4"]
    )
    assert args.acceleration == 4.0
    assert build_parser().parse_args(["predict", "-m", "m.pt", "-i", "x"]).acceleration is None

    captured = {}
    monkeypatch.setattr(
        "spectramr.pipelines.infer.run_inference_pipeline",
        lambda **kwargs: captured.update(kwargs) or {"status": "ok"},
        raising=True,
    )
    ns = _argparse.Namespace(
        model=_Path("best.pt"),
        input=_Path("data/"),
        output=_Path("out/"),
        config=_minimal_config_path(),
        device="cpu",
        acceleration=4.0,
    )
    assert predict(ns) == 0
    assert captured["acceleration"] == 4.0


def test_predict_runs_the_inference_preamble(monkeypatch):
    """``predict``'s docstring claimed parity with ``infer``; it had none of it.

    No execution ledger, no seed, no determinism policy, no ``torch.no_grad()``,
    and a hardcoded ``or "cuda"`` that bypassed the accelerated-run contract --
    even though ``"predict"`` is a registered member of ``HEAVY_PIPELINES``
    (non-negotiables 8 and 9b). Every ``predict`` run was non-reproducible while
    the docstring said otherwise (pitfall #16).
    """
    import torch

    seen = {}

    def _fake_pipeline(**kwargs):
        # Sampled *inside* the pipeline call, which is where they matter.
        seen["grad_enabled"] = torch.is_grad_enabled()
        ledger = ExecutionLedger.current()
        seen["ledger_source"] = None if ledger is None else ledger.source
        return {"status": "ok"}

    monkeypatch.setattr(
        "spectramr.pipelines.infer.run_inference_pipeline", _fake_pipeline, raising=True
    )

    cfg = _minimal_config_path()
    ns = _argparse.Namespace(
        model=_Path("best.pt"),
        input=_Path("data/"),
        output=_Path("out/"),
        config=cfg,
        device="cpu",
    )
    assert predict(ns) == 0
    assert seen["grad_enabled"] is False, "predict must run under torch.no_grad()"
    assert seen["ledger_source"] == str(cfg), (
        "predict must arm the execution ledger against the config it ran, so a "
        "knob the schema drops is recorded on this surface too"
    )


def test_predict_has_no_hardcoded_cuda_fallback():
    """9b: the device comes from the resolver, never from ``or "cuda"``."""
    import ast
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[3] / "src" / "spectramr" / "cli" / "commands" / "predict.py"
    ).read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "predict")
    literals = {
        n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert "cuda" not in literals, (
        'predict still hardcodes a "cuda" device; resolution belongs to '
        "spectramr.core.compute_device (non-negotiable 9b)"
    )
    called = {
        n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "begin_inference_run" in called, (
        "predict must share infer's preamble, not re-implement a subset"
    )


# ---------------------------------------------------------------------------
# export() ONNX branch — rewired onto the ONNXExporter SSOT (WS-C C1).
#
# The CLI previously inlined torch.onnx.export (opset 14, hardcoded axes). It now
# dispatches through ONNXExporter, passing the REAL get_sample_batch tensor as
# input_sample (satisfying the no-dummy guard).
# ---------------------------------------------------------------------------
def test_export_onnx_branch_dispatches_through_onnxexporter(monkeypatch, tmp_path):
    import torch

    from spectramr.cli.commands import export as export_cmd

    real_sample = torch.zeros(1, 1, 8, 8)
    model = torch.nn.Conv2d(1, 1, 3, padding=1)

    class _Builder:
        def __init__(self, config, device):
            pass

        def build_generator(self):
            return self

        def validate(self):
            return self

        def build(self):
            return {"generator": model}

    monkeypatch.setattr(
        "spectramr.infrastructure.validation.inference_settings.resolve_inference_settings",
        lambda *a, **k: (SimpleNamespace(logging=LoggingConfigSchema()), {}),
        raising=True,
    )
    monkeypatch.setattr(
        "spectramr.infrastructure.training.builders.model_builder.ModelBuilder",
        _Builder,
        raising=True,
    )
    ckpt = write_run_state(tmp_path / "best.pt", {"generator": model.state_dict()})
    monkeypatch.setattr(
        "spectramr.shared.utils.data_utils.get_sample_batch",
        lambda *a, **k: real_sample,
        raising=True,
    )

    calls = {}

    class _SpyExporter:
        def __init__(self, opset_version=17):
            calls["opset"] = opset_version

        def export(self, m, path, input_sample=None, **kw):
            calls["model"] = m
            calls["input_sample"] = input_sample
            calls["path"] = path
            return path

    monkeypatch.setattr("spectramr.exports.onnx.ONNXExporter", _SpyExporter, raising=True)

    ns = _argparse.Namespace(model=ckpt, format="onnx", config=tmp_path / "c.yaml")
    rc = export_cmd.export(ns)

    assert rc == 0
    assert calls["model"] is model
    # The REAL sample (not a fabricated dummy) is what gets traced.
    assert calls["input_sample"] is real_sample
    assert calls["opset"] == 17


def test_load_clean_volumes_from_h5_populates_real_assets(monkeypatch, tmp_path):
    """The .h5 loader prepares a real-asset MetricContext per content_id.

    Regression for WS1: the multi-coil reference (coil images + smaps) that the
    pseudo-GT produces must reach the metric context as REAL assets rather than
    being discarded to magnitude.
    """
    import torch

    from spectramr.core.metrics.context import MetricContext
    from spectramr.data.sources.meta_eval_clean_refs import load_clean_volumes_from_h5

    c, h, w = 4, 8, 8
    smaps = torch.ones(1, c, h, w, dtype=torch.complex64) / (c**0.5)
    coil_images = torch.ones(1, c, h, w, dtype=torch.complex64)
    x_gt_mag = torch.ones(1, 1, h, w)
    p99 = torch.tensor(1.0)

    (tmp_path / "2022091411_T201.h5").write_bytes(b"")
    monkeypatch.setattr(
        "spectramr.data.pseudo_gt_reference.synthesize_pseudo_gt",
        lambda *a, **k: (coil_images, smaps, x_gt_mag, p99),
        raising=True,
    )

    assets: dict[str, object] = {}
    volumes = load_clean_volumes_from_h5(tmp_path, max_subjects=1, assets_out=assets)

    assert volumes and volumes[0][0] == "2022091411_T2"
    ctx = assets["2022091411_T2"]
    assert isinstance(ctx, MetricContext)
    assert ctx.coil_maps is smaps  # real maps threaded, not synthesised
    assert ctx.y_kspace is not None
    assert ctx.reconstructor is not None


class TestAuditEmitsResolvedConfig:
    """The audit resolves the same config training will, so it must record it.

    Before this, the pre-flight surface — the one whose entire job is to catch
    problems before GPU time — was the only one leaving no artifact: its report
    goes to stdout and under ``--json`` to a pipe. A config's dropped knobs were
    therefore discoverable only after committing to the run.
    """

    CONFIG = """config_version: '1.0'
model:
  model_type: unet
data:
  loader:
    batch_size: 2
training:
  max_iterations: 10
optimization:
  optimizer:
    learning_rate: 1.0e-4
logging: {}
"""

    def _run(self, tmp_path, extra_yaml="", args=()):
        import os
        import subprocess
        import sys

        cfg = tmp_path / "arm.yaml"
        cfg.write_text(self.CONFIG + extra_yaml)
        # Inherit the environment (PYTHONPATH included) rather than replacing it:
        # a stripped env makes spectramr unimportable in the child, and the test
        # would then "fail" for a reason unrelated to what it asserts.
        env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
        return subprocess.run(
            [sys.executable, "-m", "spectramr.cli", "audit", str(cfg), *args],
            capture_output=True,
            text=True,
            env=env,
        ), cfg

    def test_write_resolved_config_flag_emits_the_artifact(self, tmp_path):
        out = tmp_path / "out"
        result, _ = self._run(tmp_path, args=("--write-resolved-config", str(out)))
        assert result.returncode in (0, 1, 2), result.stderr[-2000:]

        import json

        path = out / "resolved_config.json"
        assert path.exists(), f"audit wrote no artifact. stderr:\n{result.stderr[-2000:]}"
        ledger = json.loads(path.read_text())["_ledger"]
        assert ledger["write_status"] == "ok"
        assert ledger["source"].endswith("arm.yaml")

    def test_the_audit_records_a_dropped_knob_before_any_gpu_time(self, tmp_path):
        """DEFECT: the #550 class, caught pre-flight instead of at hour eight."""
        import json

        out = tmp_path / "out"
        result, _ = self._run(
            tmp_path,
            extra_yaml="undersampling:\n  center_fraction: 0.08\n  profile_memory: true\n",
            args=("--write-resolved-config", str(out)),
        )
        path = out / "resolved_config.json"
        assert path.exists(), result.stderr[-2000:]

        dropped = [
            s
            for s in json.loads(path.read_text())["_ledger"]["substitutions"]
            if s["class_id"] == "extra_ignore_dropped"
        ]
        assert [s["path"] for s in dropped] == ["undersampling.profile_memory"]
        assert dropped[0]["severity"] == "error"

    def test_clean_config_records_no_drop(self, tmp_path):
        """CONTROL: proves the audit is not simply always reporting drops."""
        import json

        out = tmp_path / "out"
        self._run(tmp_path, args=("--write-resolved-config", str(out)))
        ledger = json.loads((out / "resolved_config.json").read_text())["_ledger"]
        dropped = [s for s in ledger["substitutions"] if s["class_id"] == "extra_ignore_dropped"]
        assert dropped == []

    def test_no_flag_means_no_artifact(self, tmp_path):
        """Opt-in: the audit must not litter directories by default."""
        _result, cfg = self._run(tmp_path)
        assert not (cfg.parent / "resolved_config.json").exists()


# ---------------------------------------------------------------------------
# export() model construction — routed onto ModelBuilder + checkpointing.weights().
#
# `export` used to read `checkpoint.get("model", checkpoint)` and bail with
#
#     "Error: Checkpoint contains state_dict, not model. Cannot export."
#
# on anything that was not a pickled nn.Module. That is every ordinary training
# checkpoint this repo writes (the weights sit under a `generator` part),
# so the verb did not work on the artifacts it exists to consume. `--config` is
# `required=True`, so the architecture was available the whole time.
#
# These tests must FAIL on the pre-fix code: it never reaches an exporter.
# ---------------------------------------------------------------------------
@_register_model("_export_witness", "reconstruction")
class _ExportWitness(_torch.nn.Module):
    """A registered generator whose width is readable off the built module."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, **kwargs):
        super().__init__()
        self.conv = _torch.nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: _torch.Tensor) -> _torch.Tensor:
        return self.conv(x)


class TestExportBuildsTheModelTheConfigDeclares:
    """`export` reconstructs the architecture rather than refusing the file."""

    @staticmethod
    def _arm(tmp_path):
        cfg = {
            "config_version": "1.0",
            "model": {
                "model_type": "_export_witness",
                "in_channels": 3,
                "out_channels": 3,
            },
            "data": {
                "sampling": {"patch_size": [16, 16]},
                "loader": {"batch_size": 1},
            },
            "optimization": {},
            "logging": {},
        }
        path = tmp_path / "arm.yaml"
        path.write_text(_yaml.safe_dump(cfg))
        return path

    @staticmethod
    def _spy_exporter(monkeypatch, calls):
        class _Spy:
            def __init__(self, opset_version=17):
                pass

            def export(self, m, path, input_sample=None, **kw):
                calls["model"] = m
                return path

        monkeypatch.setattr("spectramr.exports.onnx.ONNXExporter", _Spy, raising=True)
        monkeypatch.setattr(
            "spectramr.shared.utils.data_utils.get_sample_batch",
            lambda *a, **k: _torch.zeros(1, 3, 16, 16),
            raising=True,
        )

    @staticmethod
    def _weights_calls(src: str) -> list[tuple[object, object]]:
        """``(part, policy)`` of every ``weights(...)`` call, read off the AST."""
        import ast

        calls = []
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "weights":
                part = node.args[1].value if len(node.args) > 1 else None
                policy = next((k.value.value for k in node.keywords if k.arg == "policy"), None)
                calls.append((part, policy))
        return calls

    def test_export_loads_the_generator_part_exactly(self) -> None:
        """An export ships the trained generator, all of it: neither the EMA shadow nor a partial load."""
        app_py = (
            _Path(__file__).resolve().parents[3] / "src" / "spectramr" / "cli" / "commands" / "export.py"
        )
        assert self._weights_calls(app_py.read_text()) == [("generator", "exact")]

    def _run(self, monkeypatch, tmp_path, models):
        import argparse as _ap

        from spectramr.cli.commands import export as export_cmd

        calls: dict = {}
        self._spy_exporter(monkeypatch, calls)
        ckpt = write_run_state(tmp_path / "best.pt", models)
        rc = export_cmd.export(_ap.Namespace(model=ckpt, format="onnx", config=self._arm(tmp_path)))
        return rc, calls

    def test_a_run_state_exports(self, monkeypatch, tmp_path):
        """The file the training writer produces: its ``generator`` part is exported."""
        ref = _ExportWitness(in_channels=3, out_channels=3)
        rc, calls = self._run(monkeypatch, tmp_path, {"generator": ref.state_dict()})

        assert rc == 0, "a real training checkpoint must be exportable"
        assert "model" in calls, "the exporter was never reached"

    def test_the_exported_weights_are_the_trained_ones(self, monkeypatch, tmp_path):
        """Anti-facade: building the architecture is not the same as loading it.

        A rebuild that skipped the load would still return 0 and still hand the
        exporter an nn.Module — and would ship randomly-initialised weights
        inside a file that looks authoritative.
        """
        ref = _ExportWitness(in_channels=3, out_channels=3)
        _torch.nn.init.constant_(ref.conv.weight, 0.375)
        rc, calls = self._run(monkeypatch, tmp_path, {"generator": ref.state_dict()})

        assert rc == 0
        exported = calls["model"].state_dict()
        for k, v in ref.state_dict().items():
            assert _torch.equal(exported[k], v), f"{k} did not load"

    def test_the_declared_width_is_not_defaulted(self, monkeypatch, tmp_path):
        """The arm declares 3 channels; the schema default is 1."""
        ref = _ExportWitness(in_channels=3, out_channels=3)
        rc, calls = self._run(monkeypatch, tmp_path, {"generator": ref.state_dict()})

        assert rc == 0
        assert calls["model"].conv.in_channels == 3

    def test_a_partial_state_dict_is_refused(self, monkeypatch, tmp_path, caplog):
        """strict=True: an export is a frozen artifact handed to another runtime.

        Loading what matches and shipping the rest random is the failure mode
        `strict` exists to stop — and the reason this reader is stricter than
        the warm-start one.
        """
        import logging

        caplog.set_level(logging.ERROR, logger="spectramr.cli.commands.export")
        ref = _ExportWitness(in_channels=3, out_channels=3)
        partial = {k: v for k, v in ref.state_dict().items() if "bias" not in k}
        rc, calls = self._run(monkeypatch, tmp_path, {"generator": partial})

        assert rc == 1
        assert "model" not in calls, "a partially-loaded model reached the exporter"
        # Naming the missing key proves the load was attempted and rejected on its
        # merits, not refused for some other reason.
        assert any("conv.bias" in r.getMessage() for r in caplog.records), (
            f"the refusal did not name the missing key: {[r.getMessage() for r in caplog.records]}"
        )

    def test_a_file_without_a_generator_is_refused(self, monkeypatch, tmp_path, caplog):
        """Only the generator is exported; another part is never substituted for it."""
        import logging

        caplog.set_level(logging.ERROR, logger="spectramr.cli.commands.export")
        ref = _ExportWitness(in_channels=3, out_channels=3)
        rc, calls = self._run(monkeypatch, tmp_path, {"discriminator": ref.state_dict()})

        assert rc == 1
        assert "model" not in calls
        assert any("has no part 'generator'" in r.getMessage() for r in caplog.records), (
            f"the refusal came from somewhere else: {[r.getMessage() for r in caplog.records]}"
        )


# --------------------------------------------------------------------------
# The ``-O`` examples printed by ``--help`` must be paths the config accepts.
#
# ``TrainingSettings`` is ``extra="forbid"``, so an override naming a path that
# is neither canonical nor a folding legacy spelling does not degrade -- it
# raises out of ``apply_overrides`` before training starts. A help string is
# read at exactly the moment an operator is composing an override, so a wrong
# example there is a facade (pitfall #16): it presents a working example that
# is not one. #1314 was two such strings (``validation.val_interval``).
#
# This walks the WHOLE parser tree rather than the two known sites, so a new
# subcommand that copies the example inherits the gate.
# --------------------------------------------------------------------------

_OVERRIDE_EXAMPLE = re.compile(r"(?:-O|--override)[=\s]+([A-Za-z_][\w.]*=[^\s,)]+)")


def _iter_parsers(parser):
    """Yield ``parser`` and every parser reachable through its subparsers."""
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                yield from _iter_parsers(sub)


def _override_examples() -> list[tuple[str, str]]:
    """Every ``KEY=VALUE`` an ``-O``/``--override`` example tells a user to type.

    Scans option ``help`` strings plus each parser's own ``description`` and
    ``epilog`` -- all three render into ``--help`` output.
    """
    found: list[tuple[str, str]] = []
    for parser in _iter_parsers(build_parser()):
        texts = [parser.description or "", parser.epilog or ""]
        texts += [a.help or "" for a in parser._actions]
        for text in texts:
            found += [(parser.prog, m.group(1)) for m in _OVERRIDE_EXAMPLE.finditer(text)]
    return found


def test_every_override_example_in_cli_help_is_a_path_the_config_accepts():
    examples = _override_examples()

    # Non-vacuity in both directions: the walk must reach the nested
    # subcommand parsers, and it must actually find examples there. Without
    # this the test passes trivially if the walk or the regex ever breaks.
    progs = {prog for prog, _ in examples}
    assert examples, "walk found no -O examples at all -- the regex or the walk is broken"
    assert any(p.endswith("train") for p in progs), progs
    assert any(p.endswith("sanity_check") for p in progs), progs

    base = TrainingSettings(**_minimal_config())
    broken = []
    for prog, example in examples:
        try:
            apply_overrides(base, [example])
        except Exception as exc:
            broken.append(f"{prog}: -O {example} -> {type(exc).__name__}: {exc!s:.140}")
    assert not broken, "CLI --help advertises override paths the config rejects:\n" + "\n".join(
        broken
    )


def test_the_override_example_walk_would_catch_a_bad_path():
    """CONTROL: proves the check above fails on a path that does not exist.

    Without this, a regex that silently matches nothing would make the test
    green for the wrong reason.
    """
    base = TrainingSettings(**_minimal_config())
    with pytest.raises(Exception):  # noqa: B017 -- any refusal is the point
        apply_overrides(base, ["validation.val_interval=100"])


def test_bulk_counts_use_the_reports_definition_of_a_warning() -> None:
    """Planted violation: a passed advisory carrying severity "warning" is not a warning.

    Counting severities made three ``vf_01`` arms ERROR(strict) in the bulk run
    while the single-arm audit exited 0 (2026-09-03); the report owns the rule.
    """
    from types import SimpleNamespace

    from spectramr.cli.commands.audit_bulk import _bulk_counts

    failed_warning = SimpleNamespace(passed=False, severity="warning")
    report = SimpleNamespace(errors=[], warnings=[failed_warning])
    assert _bulk_counts(report) == (0, 1)
    advisory_only = SimpleNamespace(errors=[], warnings=[])
    assert _bulk_counts(advisory_only) == (0, 0)


def test_bulk_audit_builds_the_same_report_as_the_single_arm_audit(tmp_path, monkeypatch) -> None:
    """Planted violation: a bulk loop that calls validate_config_health directly
    never reaches this spy. Both surfaces go through ``_audit_report`` (2026-09-03)."""
    import argparse
    from types import SimpleNamespace

    from spectramr.cli.commands import audit_bulk, audit_one

    arm = tmp_path / "arm.yaml"
    arm.write_text("config_version: '1.0'\n")
    seen: list[str] = []

    def _spy(config_path, config):
        seen.append(config_path)
        return SimpleNamespace(errors=[], warnings=[], results=[], passed=True)

    monkeypatch.setattr(audit_one, "_audit_report", _spy)
    monkeypatch.setattr(
        "spectramr.config.settings.TrainingSettings.from_yaml",
        staticmethod(lambda p: SimpleNamespace()),
    )
    args = argparse.Namespace(config=tmp_path, json=False, strict=True, exclude=None, probe=False)
    audit_bulk._audit_bulk(args)
    assert seen == [str(arm)]


# ------------------------------------------------------------- --val-batches


class TestValBatchesFlag:
    """``--val-batches`` on the two verbs that run a training-time validation.

    The flag is sugar for an override, and the lowering happens once in
    ``_dispatch_training`` -- so these assert the *observable* result (what lands
    in ``args.override``), not that a helper was called.
    """

    @pytest.mark.parametrize("verb", ["train", "sanity_check"])
    def test_both_training_verbs_accept_it(self, verb):
        args = build_parser().parse_args(
            [verb, "--config", "c.yaml", "--val-batches", "2"]
        )
        assert args.val_batches == 2

    @pytest.mark.parametrize("verb", ["train", "sanity_check"])
    def test_it_defaults_to_none_so_a_plain_run_is_unchanged(self, verb):
        args = build_parser().parse_args([verb, "--config", "c.yaml"])
        assert args.val_batches is None

    def _dispatch(self, monkeypatch, argv):
        """Parse ``argv`` and run the dispatcher with the bootstrap stubbed out."""
        import spectramr.main as _main

        seen: dict[str, object] = {}
        monkeypatch.setattr(
            _main, "train_command", lambda a: seen.update(override=a.override)
        )
        monkeypatch.setattr(
            _main, "sanity_check_command", lambda a: seen.update(override=a.override)
        )
        args = build_parser().parse_args(argv)
        args.func(args)
        return seen["override"]

    @pytest.mark.parametrize(
        ("verb", "flag"), [("train", "--val-batches"), ("sanity_check", "--val-batches")]
    )
    def test_dispatch_lowers_it_onto_the_key_the_framework_reads(
        self, monkeypatch, verb, flag
    ):
        overrides = self._dispatch(
            monkeypatch, [verb, "--config", "c.yaml", flag, "3"]
        )
        assert overrides == ["validation.loader.num_batches=3"]

    def test_it_composes_with_an_unrelated_override(self, monkeypatch):
        overrides = self._dispatch(
            monkeypatch,
            ["train", "--config", "c.yaml", "-O", "training.max_iterations=5",
             "--val-batches", "1"],
        )
        assert overrides == [
            "training.max_iterations=5",
            "validation.loader.num_batches=1",
        ]

    def test_without_the_flag_no_override_is_invented(self, monkeypatch):
        assert self._dispatch(monkeypatch, ["train", "--config", "c.yaml"]) is None

    def test_conflicting_with_an_explicit_override_raises(self, monkeypatch):
        with pytest.raises(ValueError, match=r"conflicts with the override"):
            self._dispatch(
                monkeypatch,
                ["train", "--config", "c.yaml",
                 "-O", "validation.loader.num_batches=9", "--val-batches", "1"],
            )

    def test_the_override_it_emits_survives_the_real_loader(self):
        """The lowering is only worth anything if `apply_overrides` accepts it."""
        settings = TrainingSettings(**_minimal_config())
        updated = apply_overrides(settings, ["validation.loader.num_batches=2"])
        assert updated.validation.loader.num_batches == 2


def test_train_parser_accepts_validate_only_and_the_dispatcher_forwards_it(monkeypatch):
    """``--validate-only`` is a train flag that reaches ``main.train_command`` as a bool."""
    import spectramr.main as main_mod
    from spectramr.cli.commands import train as train_cmd

    ns = build_parser().parse_args(["train", "--config", "a.yaml", "--validate-only"])
    assert ns.validate_only is True
    assert build_parser().parse_args(["train", "--config", "a.yaml"]).validate_only is False

    seen = {}
    monkeypatch.setattr(main_mod, "train_command", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(main_mod, "sanity_check_command", lambda args: None)
    assert train_cmd._dispatch_training(ns, is_sanity_check=False) == 0
    assert seen["validate_only"] is True


def test_train_distributed_parser_accepts_validate_only_and_forwards_it(monkeypatch):
    """The sharded arms launch through ``train-distributed``; the flag must reach it too."""
    import spectramr.pipelines.distributed as distributed_mod
    from spectramr.cli.commands import train_distributed as dist_cmd

    ns = build_parser().parse_args(["train-distributed", "--config", "a.yaml", "--validate-only"])
    assert ns.validate_only is True
    seen = {}
    monkeypatch.setattr(
        distributed_mod,
        "run_distributed_training",
        lambda **kw: seen.update(kw) or {"success": True},
    )
    assert dist_cmd.train_distributed(ns) == 0
    assert seen["validate_only"] is True and seen["config_path"] == "a.yaml"


class TestTrainDistributedExitCode:
    """The pipeline reports most failures by returning ``success=False``, not by raising.

    ``train_distributed`` used to discard the result and return 0, so under ``torchrun`` a
    resume that found no checkpoint or a pipeline that refused to build exited 0 and a Slurm
    script went on to report "Training completed". ``spectramr train`` already applied the rule.
    """

    @staticmethod
    def _run(monkeypatch, result):
        import spectramr.pipelines.distributed as distributed_mod
        from spectramr.cli.commands import train_distributed as dist_cmd

        ns = build_parser().parse_args(["train-distributed", "--config", "a.yaml"])
        monkeypatch.setattr(distributed_mod, "run_distributed_training", lambda **kw: result)
        return dist_cmd.train_distributed(ns)

    def test_a_successful_result_exits_zero(self, monkeypatch):
        assert self._run(monkeypatch, {"success": True}) == 0

    def test_planted_a_failed_result_exits_nonzero(self, monkeypatch, caplog):
        """The probe run: 'Resume failed' was returned, not raised, and exited 0."""
        with caplog.at_level("ERROR"):
            code = self._run(
                monkeypatch, {"success": False, "error": "Resume failed: no checkpoint found"}
            )
        assert code == 1
        assert "no checkpoint found" in caplog.text

    @pytest.mark.parametrize("result", [None, {}, {"success": 1}, {"success": "yes"}, "ok"])
    def test_only_an_explicit_true_is_success(self, monkeypatch, result):
        """An absent or truthy-but-not-True flag is unknown, not a pass (#181)."""
        assert self._run(monkeypatch, result) == 1


def _trained_run(tmp_path, *, batch_size=3, extra=()):
    """A run dir whose resolved_config.json froze ``data.loader.batch_size``, and its checkpoint."""
    from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config

    settings = apply_overrides(
        TrainingSettings.from_yaml(str(_minimal_config_path())),
        [
            "training.output_dir=experiments/results/arm",
            "metrics.output_dir=experiments/results/arm/metrics",
            f"data.loader.batch_size={batch_size}",
            *extra,
        ],
    )
    run_dir = tmp_path / "campaigns" / "c" / "arm"
    (run_dir / "checkpoints").mkdir(parents=True)
    write_resolved_config(run_dir, settings, run_id="t")
    return run_dir, run_dir / "checkpoints" / "step_00000010.safetensors"


def _edited_yaml(tmp_path, *, batch_size):
    cfg = _yaml.safe_load(_minimal_config_path().read_text())
    apply_dotted_override(cfg, "data.loader.batch_size", batch_size)
    arm = tmp_path / "arm.yaml"
    arm.write_text(_yaml.safe_dump(cfg))
    return arm


@pytest.mark.parametrize("torchrun", [False, True])
def test_infer_test_split_runs_a_validate_only_pass_on_the_checkpoint(monkeypatch, tmp_path, torchrun):
    """`infer --test-split` is the route a `test_pass: infer` arm's test set is scored by."""
    from spectramr.cli.commands import infer_regrade as regrade

    seen: dict[str, object] = {}
    monkeypatch.setattr(regrade, "train", lambda a: seen.update(entry="train", args=a) or 0)
    monkeypatch.setattr(regrade, "train_distributed", lambda a: seen.update(entry="dist", args=a) or 0)
    if torchrun:
        monkeypatch.setenv("WORLD_SIZE", "1")
    else:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
    run_dir, ckpt = _trained_run(tmp_path)
    arm = _edited_yaml(tmp_path, batch_size=5)
    args = build_parser().parse_args(
        ["infer", "--checkpoint", str(ckpt), "--config", str(arm), "--test-split"]
    )
    assert args.func(args) == 0
    assert seen["entry"] == ("dist" if torchrun else "train")
    run = seen["args"]
    assert run.validate_only and run.frozen_config and run.resume == str(ckpt)
    routed = dict(o.split("=", 1) for o in run.override)
    assert routed["training.test_pass_only"] == "true"
    # The re-grade writes under <run>/inference/, never the run's own directory (X10).
    assert routed["training.output_dir"] == str(run_dir / "inference")
    assert routed["metrics.output_dir"] == str(run_dir / "inference" / "metrics")
    assert routed["logging.sinks.dir"] == str(run_dir / "inference" / "logs")


def test_uses_resolved_config_not_edited_yaml(monkeypatch, tmp_path):
    """A YAML edited after training must not change the pipeline the checkpoint is graded under."""
    import spectramr.main as main_mod
    import spectramr.pipelines as pipelines

    captured: dict[str, Any] = {}

    def _pipeline(settings, **kwargs):
        captured.update(settings=settings, **kwargs)
        return {"success": True}

    monkeypatch.setattr(pipelines, "run_training_pipeline", _pipeline, raising=False)
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    run_dir, ckpt = _trained_run(tmp_path, batch_size=3)
    arm = _edited_yaml(tmp_path, batch_size=5)
    args = build_parser().parse_args(
        ["infer", "--checkpoint", str(ckpt), "-c", str(arm), "--test-split", "--device", "cpu"]
    )
    assert args.func(args) == 0
    assert captured["settings"].data.loader.batch_size == 3
    assert captured["settings"].training.test_pass_only is True
    assert captured["validate_only"] is True and captured["resume_path"] == str(ckpt)
    assert captured["settings"].training.output_dir == str(run_dir / "inference")
    assert ExecutionLedger.current().source == str(run_dir / "resolved_config.json")


@pytest.mark.parametrize("asserted", [29, 35])
def test_infer_test_split_carries_the_legacy_timesteps_assertion_into_model_kwargs(
    monkeypatch, tmp_path, asserted
):
    """``--legacy-checkpoint-timesteps`` rides the frozen-config route ``campaign infer`` tasks use."""
    import spectramr.main as main_mod
    import spectramr.pipelines as pipelines

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        pipelines,
        "run_training_pipeline",
        lambda settings, **kw: captured.update(settings=settings) or {"success": True},
        raising=False,
    )
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # The copy must equal its owner, or the snapshot rebuild refuses it before the assertion is read.
    _run_dir, ckpt = _trained_run(
        tmp_path, extra=("model.model_kwargs.timesteps=29", "training.diffusion.timesteps=29")
    )
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "--device", "cpu", "--legacy-checkpoint-timesteps", str(asserted),
        ]
    )
    if asserted != 29:
        with pytest.raises(SystemExit, match="declares T=29"):
            args.func(args)
        assert captured == {}
        return
    assert args.func(args) == 0
    assert captured["settings"].model.model_kwargs["legacy_checkpoint_timesteps"] == 29


@pytest.mark.parametrize("model_type", ["kspace_cold_diffusion", None])
def test_infer_test_split_carries_the_pe_gap_rule_into_model_kwargs(
    monkeypatch, tmp_path, model_type
):
    """``--pe-gap-rule`` rides the frozen-config route; an arm with no pe_gap plane is refused."""
    import spectramr.main as main_mod
    import spectramr.pipelines as pipelines

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        pipelines,
        "run_training_pipeline",
        lambda settings, **kw: captured.update(settings=settings) or {"success": True},
        raising=False,
    )
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    extra = () if model_type is None else (f"model.model_type={model_type}",)
    _run_dir, ckpt = _trained_run(tmp_path, extra=extra)
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "--device", "cpu", "--pe-gap-rule", "column",
        ]
    )
    if model_type is None:
        with pytest.raises(SystemExit, match=r"--pe-gap-rule column: .*builds no pe_gap plane"):
            args.func(args)
        assert captured == {}
        return
    assert args.func(args) == 0
    assert captured["settings"].model.model_kwargs["kspace_pe_gap_rule"] == "column"


@pytest.mark.parametrize("obs", ["measurement", None])
def test_infer_test_split_keys_its_dir_by_the_reverse_override(monkeypatch, tmp_path, obs):
    """The override reaches the frozen settings and the pass writes to inference/reverse_<mode>[_<obs>]."""
    import spectramr.main as main_mod
    import spectramr.pipelines as pipelines

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        pipelines,
        "run_training_pipeline",
        lambda settings, **kw: captured.update(settings=settings) or {"success": True},
        raising=False,
    )
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    run_dir, ckpt = _trained_run(
        tmp_path,
        extra=(
            "model.model_type=kspace_cold_diffusion",
            "physics.data_consistency.method=noise_adaptive",
        ),
    )
    flags = ["--reverse-mode", "replace_freeze_dc_t0"]
    flags += [] if obs is None else ["--reverse-observed-input", obs]
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "--device", "cpu", *flags,
        ]
    )
    assert args.func(args) == 0
    settings = captured["settings"]
    assert settings.model.model_kwargs["reverse_sampling_mode"] == "replace_freeze_dc_t0"
    assert settings.model.model_kwargs.get("reverse_observed_input") == obs
    keyed = "reverse_replace_freeze_dc_t0" + ("" if obs is None else f"_{obs}")
    assert Path(settings.training.output_dir) == run_dir / "inference" / keyed


def test_infer_test_split_applies_a_list_override_to_the_frozen_settings(monkeypatch, tmp_path):
    """-O extends a list-valued setting after the rebuild, into its own keyed and stamped pass."""
    import json

    import spectramr.main as main_mod
    import spectramr.pipelines as pipelines
    from spectramr.cli.inference_dispatch import SOURCE_JSON
    from spectramr.core.run_artifacts import override_key

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        pipelines,
        "run_training_pipeline",
        lambda settings, **kw: captured.update(settings=settings) or {"success": True},
        raising=False,
    )
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    run_dir, ckpt = _trained_run(tmp_path)
    line = 'validation.scoring.compute=["psnr","ssim","lpips"]'
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "--device", "cpu", "-O", line,
        ]
    )
    assert args.func(args) == 0
    settings = captured["settings"]
    assert settings.validation.scoring.compute == ["psnr", "ssim", "lpips"]
    assert settings.data.loader.batch_size == 3  # still the frozen config, not the edited YAML
    keyed = run_dir / "inference" / f"override_{override_key([line])}"
    assert Path(settings.training.output_dir) == keyed
    assert json.loads((keyed / SOURCE_JSON).read_text())["overrides"] == [line]
    assert not (run_dir / "inference" / SOURCE_JSON).exists()


def test_infer_test_split_refuses_an_override_the_frozen_settings_reject(tmp_path):
    _run_dir, ckpt = _trained_run(tmp_path)
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "-O", "validation.scoring.compute=7",
        ]
    )
    with pytest.raises(SystemExit, match="-O: "):
        args.func(args)


def test_plain_infer_refuses_an_override_it_would_not_read():
    args = build_parser().parse_args(["infer", "--checkpoint", "/x/best.pt", "-O", "a.b=1"])
    with pytest.raises(SystemExit, match="--test-split re-grade only"):
        args.func(args)


def test_infer_test_split_refuses_an_illegal_reverse_override(tmp_path):
    _run_dir, ckpt = _trained_run(tmp_path, extra=("model.model_type=kspace_cold_diffusion",))
    args = build_parser().parse_args(
        [
            "infer", "--checkpoint", str(ckpt), "-c", str(_edited_yaml(tmp_path, batch_size=3)),
            "--test-split", "--reverse-mode", "single_call_dc",
            "--reverse-observed-input", "measurement",
        ]
    )
    with pytest.raises(SystemExit, match="is read only by"):
        args.func(args)


def test_missing_resolved_config_raises(tmp_path):
    """No frozen config beside the checkpoint: refuse rather than grade under the YAML."""
    run_dir = tmp_path / "arm"
    (run_dir / "checkpoints").mkdir(parents=True)
    arm = _edited_yaml(tmp_path, batch_size=5)
    args = build_parser().parse_args(
        [
            "infer",
            "--checkpoint",
            str(run_dir / "checkpoints" / "best.safetensors"),
            "-c",
            str(arm),
            "--test-split",
        ]
    )
    with pytest.raises(SystemExit, match=f"resolved_config.json in .*{run_dir.name}"):
        args.func(args)


def test_frozen_config_needs_validate_only():
    args = build_parser().parse_args(
        ["train", "-c", "a.yaml", "--resume", "c.safetensors", "--frozen-config"]
    )
    with pytest.raises(SystemExit, match="--validate-only"):
        args.func(args)


@pytest.mark.parametrize("torchrun", [False, True])
def test_infer_test_split_of_a_deepspeed_run_needs_torchrun(monkeypatch, tmp_path, torchrun):
    """The 2026-11-05 rescore ran DeepSpeed arms single-process: the build refused after
    loading the data. The frozen strategy now refuses up front and names the launch."""
    from spectramr.cli.commands import infer_regrade as regrade

    seen: dict[str, object] = {}
    monkeypatch.setattr(regrade, "train", lambda a: seen.update(entry="train") or 0)
    monkeypatch.setattr(regrade, "train_distributed", lambda a: seen.update(entry="dist") or 0)
    if torchrun:
        monkeypatch.setenv("WORLD_SIZE", "1")
    else:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
    _run_dir, ckpt = _trained_run(tmp_path, extra=("parallel.strategy=deepspeed", "parallel.deepspeed.enabled=true"))
    args = build_parser().parse_args(
        ["infer", "--checkpoint", str(ckpt), "--config", str(_edited_yaml(tmp_path, batch_size=3)), "--test-split"]
    )
    if torchrun:
        assert args.func(args) == 0 and seen == {"entry": "dist"}
    else:
        with pytest.raises(SystemExit, match=r"torch\.distributed\.run"):
            args.func(args)
        assert seen == {}


def test_infer_test_split_refuses_without_a_config():
    args = build_parser().parse_args(["infer", "--checkpoint", "c.safetensors", "--test-split"])
    with pytest.raises(SystemExit, match="needs --config"):
        args.func(args)


def test_infer_test_split_refuses_an_output_it_would_not_write_to():
    argv = ["infer", "--checkpoint", "/r/checkpoints/a.safetensors", "-c", "a.yaml", "--test-split"]
    args = build_parser().parse_args([*argv, "--output", "elsewhere"])
    with pytest.raises(SystemExit, match="takes no --output"):
        args.func(args)


def test_infer_test_split_refuses_a_checkpoint_outside_a_run(tmp_path):
    args = build_parser().parse_args(
        ["infer", "--checkpoint", str(tmp_path / "c.safetensors"), "-c", "a.yaml", "--test-split"]
    )
    with pytest.raises(SystemExit, match="checkpoints/"):
        args.func(args)


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["--compare", "--no-qc"], "--qc"),
        (["--compare", "--task", "gan"], "--task"),
        (["--contrast-pairs", "vs_baseline", "--labels", "a,b"], "--labels"),
        (["--contrast-pairs", "vs_baseline", "-c", "a.yaml"], "--config"),
    ],
)
def test_report_cross_run_modes_refuse_flags_they_do_not_read(tmp_path, capsys, argv, flag):
    args = build_parser().parse_args(["report", "-e", str(tmp_path), *argv])
    assert args.func(args) == 2
    assert flag in capsys.readouterr().out


def test_report_dashboard_builds_the_hub_and_refuses_render_flags(tmp_path, capsys):
    args = build_parser().parse_args(["report", "-e", str(tmp_path), "--dashboard", "--compare"])
    assert args.func(args) == 2
    assert "--compare" in capsys.readouterr().out
    args = build_parser().parse_args(["report", "-e", str(tmp_path), "--dashboard"])
    assert args.func(args) == 0
    assert (tmp_path / "index.html").exists()


def test_report_dashboard_writes_into_out_root_only(tmp_path):
    src, out = tmp_path / "campaigns", tmp_path / "hub"
    src.mkdir()
    args = build_parser().parse_args(
        ["report", "-e", str(src), "--dashboard", "--out-root", str(out)]
    )
    assert args.func(args) == 0
    assert (out / "index.html").exists()
    assert list(src.iterdir()) == []


def test_report_dashboard_on_one_run_writes_under_its_report(tmp_path):
    run = tmp_path / "camp" / "arm"
    run.mkdir(parents=True)
    (run / "run_summary.json").write_text('{"run_id": "arm", "success": true}')
    args = build_parser().parse_args(["report", "-e", str(run), "--dashboard"])
    assert args.func(args) == 0
    assert list((run / "report" / "hub" / "run").glob("*.html"))
    assert not (run / "index.html").exists()


def test_ablation_exits_nonzero_when_baseline_failed(tmp_path, monkeypatch):
    """A failed arm is recorded in the JSON; the verb must still exit non-zero."""
    from spectramr.cli.commands import ablation as ablation_cmd
    from spectramr.pipelines import ablation as ablation_mod

    cfg = tmp_path / "arm.yaml"
    cfg.write_text("{}\n")
    monkeypatch.setattr(
        ablation_mod,
        "run_ablation_study",
        lambda **_: {"baseline_metrics": {"error": "boom"}, "ablations": {}, "impact_analysis": {}},
    )
    args = SimpleNamespace(
        config=str(cfg), vary=["lr=1e-3"], output_dir=str(tmp_path / "out"), max_iterations=None, device=None
    )
    parsed = []
    monkeypatch.setattr(
        ablation_cmd, "_parse_vary_specs", lambda vary: parsed.append(vary) or {"lr": {"overrides": {}}}
    )
    assert ablation_cmd.ablation(args) == 1
    assert parsed == [["lr=1e-3"]]


# --- infer --calibrate-residual (Stage A, A3) ------------------------------------


def _calibrate(ckpt, *extra):
    return build_parser().parse_args(
        ["infer", "--checkpoint", str(ckpt), "-c", "a.yaml", "--calibrate-residual", *extra]
    )


def _disjoint(monkeypatch):
    """The calibration manifest of these arms is not on disk; report it as verified disjoint."""
    import spectramr.infrastructure.builders.directors.test_split as test_split

    monkeypatch.setattr(test_split, "assert_calibration_split_verified", lambda s: None)


def _calibration_settings_pass_through(monkeypatch):
    """The minimal unet arm is no cold-diffusion arm; keep the frozen settings as they are."""
    import spectramr.config.overrides as overrides

    seen: list[list[str]] = []
    monkeypatch.setattr(overrides, "apply_overrides", lambda s, lines: seen.append(lines) or s)
    return seen


def test_infer_calibrate_residual_checks_the_split_then_runs_the_flagged_test_split_pass(
    monkeypatch, tmp_path
):
    """The pass is the validate-only test-split re-grade under residual.calibrate (A4b)."""
    from spectramr.cli.commands import infer_regrade as regrade
    from spectramr.cli.inference_dispatch import CALIBRATE_RESIDUAL_OVERRIDE

    _disjoint(monkeypatch)
    seen = _calibration_settings_pass_through(monkeypatch)
    routed = []
    monkeypatch.setattr(regrade, "_infer_test_split", lambda a, **k: routed.append(k) or 0)
    _run_dir, ckpt = _trained_run(tmp_path, extra=("data.source.calibration_index_path=cal.json", 'data.pairing.contrasts=["T1","T2"]'))
    args = _calibrate(ckpt, "-O", "validation.scoring.compute=[\"psnr\"]")
    assert args.func(args) == 0
    assert routed == [{"extra_overrides": (CALIBRATE_RESIDUAL_OVERRIDE,)}]
    assert seen == [['validation.scoring.compute=["psnr"]', CALIBRATE_RESIDUAL_OVERRIDE]]


def test_infer_calibrate_residual_reaches_train_with_the_override(monkeypatch, tmp_path):
    """Through the real test-split route: a validate-only resume keyed by the override."""
    from spectramr.cli.commands import infer_regrade as regrade
    from spectramr.cli.inference_dispatch import CALIBRATE_RESIDUAL_OVERRIDE

    _disjoint(monkeypatch)
    _calibration_settings_pass_through(monkeypatch)
    runs = []
    monkeypatch.setattr(regrade, "train", lambda a: runs.append(a) or 0)
    _run_dir, ckpt = _trained_run(tmp_path, extra=("data.source.calibration_index_path=cal.json", 'data.pairing.contrasts=["T1","T2"]'))
    assert _calibrate(ckpt).func(_calibrate(ckpt)) == 0
    (run,) = runs
    assert run.validate_only and run.frozen_config and run.resume == str(ckpt)
    assert CALIBRATE_RESIDUAL_OVERRIDE in run.override
    # The table is fitted on the validation pass, so this route never skips it.
    assert "training.test_pass_only=false" in run.override


def test_infer_calibrate_residual_refuses_an_arm_without_a_calibration_split(monkeypatch, tmp_path):
    _calibration_settings_pass_through(monkeypatch)
    _run_dir, ckpt = _trained_run(tmp_path)
    with pytest.raises(SystemExit, match="calibration_index_path declared"):
        _calibrate(ckpt).func(_calibrate(ckpt))


def test_the_calibrate_key_is_owned_by_the_flag():
    from spectramr.cli.inference_dispatch import normalize_inference_overrides

    with pytest.raises(ValueError, match="use --calibrate-residual"):
        normalize_inference_overrides(["validation.sampling.residual.calibrate=true"])


@pytest.mark.parametrize(
    "extra",
    [
        ("--test-split",),
        ("--input", "x.h5"),
        ("--output", "out"),
        ("--from-yaml",),
        ("--reverse-mode", "single_call_dc"),
        ("--legacy-checkpoint-timesteps", "8"),
        ("--pe-gap-rule", "column"),
    ],
)
def test_infer_calibrate_residual_refuses_a_flag_it_would_not_read(tmp_path, extra):
    args = _calibrate(tmp_path / "checkpoints" / "best.pt", *extra)
    with pytest.raises(SystemExit, match=f"does not read {extra[0]}"):
        args.func(args)


def test_infer_calibrate_residual_needs_a_config_and_a_run_checkpoint(tmp_path):
    args = build_parser().parse_args(["infer", "--checkpoint", "c.pt", "--calibrate-residual"])
    with pytest.raises(SystemExit, match="needs --config"):
        args.func(args)
    with pytest.raises(SystemExit, match="checkpoints/"):
        _calibrate(tmp_path / "c.pt").func(_calibrate(tmp_path / "c.pt"))


def test_infer_calibrate_residual_defaults_off():
    assert build_parser().parse_args(["infer", "--checkpoint", "c.pt"]).calibrate_residual is False


def test_infer_calibrate_residual_refuses_an_unverified_split(monkeypatch, tmp_path):
    _calibration_settings_pass_through(monkeypatch)
    _run_dir, ckpt = _trained_run(tmp_path, extra=("data.source.calibration_index_path=cal.json",))
    with pytest.raises(SystemExit, match="disjointness cannot be verified"):
        _calibrate(ckpt).func(_calibrate(ckpt))


def test_audit_applies_its_overrides_before_the_witnesses(monkeypatch) -> None:
    """``audit -O`` grades the config the run trains; a campaign's overrides reach the witness."""
    import argparse
    from pathlib import Path

    from spectramr.cli import app
    from spectramr.cli.commands import audit_one

    c0 = "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
    parsed = app.build_parser().parse_args(
        ["audit", c0, "-O", "physics.coil_processing.estimation.calibration_region=full_input_acs"]
    )
    assert parsed.override == ["physics.coil_processing.estimation.calibration_region=full_input_acs"]

    seen: list = []

    def stop(_path, config):
        seen.append(config)
        raise SystemExit(0)

    monkeypatch.setattr(audit_one, "_audit_report", stop)
    with pytest.raises(SystemExit):
        audit_one._audit_one(argparse.Namespace(json=True, override=parsed.override), str(Path(c0)))
    estimation = seen[0].physics.coil_processing.estimation
    assert estimation.calibration_region == "full_input_acs" and estimation.acs_size == 5


def test_importing_the_cli_app_needs_no_torch() -> None:
    """The fp32 policy is imported inside the probe gate, so a dry run stays torch-free."""
    import subprocess
    import sys

    code = 'import sys; sys.modules["torch"] = None; import spectramr.cli.app'
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]


def test_report_mlflow_flags_need_dashboard_and_sync(tmp_path, capsys):
    args = build_parser().parse_args(["report", "-e", str(tmp_path), "--sync-mlflow"])
    assert args.func(args) == 2
    assert "only apply with --dashboard" in capsys.readouterr().out
    args = build_parser().parse_args(
        ["report", "-e", str(tmp_path), "--dashboard", "--tracking-uri", "sqlite:///x.db"]
    )
    assert args.func(args) == 2
    assert "only with --sync-mlflow" in capsys.readouterr().out


def test_cli_app_source_carries_no_round_tags() -> None:
    """Rationale comments only: dated review-round tags belong in ``git blame``."""
    from tests.unit.cli._cli_source import cli_source

    assert "Round-11" not in cli_source()


class TestExportOutputPaths:
    def test_torchscript_never_overwrites_a_pt_checkpoint(self, tmp_path):
        from spectramr.cli.commands.export import export_output_paths

        ckpt = tmp_path / "best.pt"
        for fmt in ("torchscript", "both"):
            _, ts = export_output_paths(ckpt, fmt)
            assert ts == tmp_path / "best.torchscript.pt"
            assert ts != ckpt

    def test_onnx_name_is_unchanged(self, tmp_path):
        from spectramr.cli.commands.export import export_output_paths

        onnx, ts = export_output_paths(tmp_path / "best.pt", "onnx")
        assert onnx == tmp_path / "best.onnx" and ts is None

    def test_an_output_equal_to_the_input_is_refused(self, tmp_path):
        import pytest

        from spectramr.cli.commands.export import export_output_paths

        with pytest.raises(ValueError, match="overwrite"):
            export_output_paths(tmp_path / "m.onnx", "onnx")


def test_infer_test_split_refuses_a_gated_checkpoint_when_the_gate_is_required(monkeypatch, tmp_path):
    """The re-grade skips the predict loop, so a required gate cannot run there."""
    import spectramr.infrastructure.checkpointing.restore as restore
    import spectramr.infrastructure.validation.resolved_config_rebuild as rebuild
    from spectramr.cli.commands import infer_regrade as regrade
    from spectramr.domain.exceptions import ConfigurationError

    _, ckpt = _trained_run(tmp_path)
    arm = _edited_yaml(tmp_path, batch_size=5)
    declared = {"certification": {"ood_gate": {"on_reject": "abstain", "require_gate": True}}}
    monkeypatch.setattr(rebuild, "regrade_declared", lambda c: (declared, tmp_path / "r.json"))
    monkeypatch.setattr(restore, "read_calibration_section", lambda c: {"alpha": 0.1})
    monkeypatch.setattr(regrade, "train", lambda a: pytest.fail("reached the re-grade"))
    args = build_parser().parse_args(
        ["infer", "--checkpoint", str(ckpt), "--config", str(arm), "--test-split"]
    )
    with pytest.raises(ConfigurationError, match="test-split"):
        args.func(args)


def test_main_installs_the_sigterm_exit_before_dispatching(monkeypatch):
    import spectramr.cli.app as app_mod
    import spectramr.core.process_shutdown as shutdown

    order: list[str] = []

    class _Parser:
        def parse_args(self, argv):
            return argparse.Namespace(command="probe", func=lambda a: order.append("command") or 0)

    monkeypatch.setattr(app_mod, "build_parser", lambda: _Parser())
    monkeypatch.setattr(shutdown, "install_sigterm_exit", lambda *a, **k: order.append("install"))
    assert main([]) == 0
    assert order == ["install", "command"]


def test_infer_with_validation_keeps_the_validation_pass(monkeypatch, tmp_path):
    from spectramr.cli.commands import infer_regrade as regrade

    runs = []
    monkeypatch.setattr(regrade, "train", lambda a: runs.append(a) or 0)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    _run_dir, ckpt = _trained_run(tmp_path)
    arm = _edited_yaml(tmp_path, batch_size=5)
    argv = ["infer", "--checkpoint", str(ckpt), "-c", str(arm), "--with-validation"]
    args = build_parser().parse_args([*argv, "--test-split"])
    assert args.func(args) == 0
    assert "training.test_pass_only=false" in runs[0].override
    plain = build_parser().parse_args(argv)
    with pytest.raises(SystemExit, match="--with-validation applies to a --test-split"):
        plain.func(plain)
