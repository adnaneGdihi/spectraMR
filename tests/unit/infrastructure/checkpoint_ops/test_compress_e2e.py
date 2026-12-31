"""SPEC-LIFECYCLE-001 Q1/Q7: the CLI route writes a compressed child that the infer load fires on."""

import inspect

import torch
import yaml

from spectramr.cli.app import main
from spectramr.infrastructure.checkpoint_ops import runner_io
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.quantized_load import apply_checkpoint_quantization
from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
from spectramr.pipelines import infer_model

from ._compress_support import net, settings, state_of, write_state


def _run_cli(tmp_path, monkeypatch, name, source, block, out):
    monkeypatch.setattr(runner_io, "load_settings", lambda *a, **k: settings("image"))
    monkeypatch.setattr(runner_io, "build_model_and_loaders", lambda *a, **k: (net(), {}))
    path = tmp_path / f"{name}.yaml"
    body = {
        "operation": name,
        "sources": [str(source)],
        "device": "cpu",
        "output": str(out),
        "block": block,
    }
    path.write_text(yaml.safe_dump(body))
    assert main(["checkpoint-op", "run", str(path)]) == 0
    return codecs.read(out)


def test_cli_prune_then_ptq_writes_a_child_whose_load_fakequantizes(tmp_path, monkeypatch):
    src = write_state(tmp_path / "run" / "checkpoints" / "step_00000010.pt", state_of(net()))
    pruned_path = tmp_path / "run" / "p" / "checkpoints" / "step_00000010.pt"
    pruned = _run_cli(
        tmp_path, monkeypatch, "prune_static", src,
        {"pruning": {"method": "l1_global", "amount": 0.3}}, pruned_path,
    )  # fmt: skip
    assert pruned["meta"]["manifest"]["lifecycle"]["history"] == ["prune_static"]
    assert not apply_checkpoint_quantization(net(), pruned_path)  # no compress_ptq in it

    child_path = tmp_path / "run" / "q" / "checkpoints" / "step_00000010.pt"
    child = _run_cli(
        tmp_path,
        monkeypatch,
        "compress_ptq",
        pruned_path,
        {"quantization": {"method": "int8_weight"}},
        child_path,
    )
    life = child["meta"]["manifest"]["lifecycle"]
    assert life["history"] == ["prune_static", "compress_ptq"] and life["stage"] == "compress"
    assert set(child["ops"]) == {"prune_static", "compress_ptq"}

    model = net()
    model.load_state_dict(child["models"]["generator"])
    x = torch.randn(1, 1, 8, 8)
    before = model(x)
    assert apply_checkpoint_quantization(model, child_path)  # the infer-load owner fires
    assert not torch.equal(before, model(x))


def test_both_infer_load_paths_call_the_quantization_owner():
    for fn in (BaseInferenceStrategy.load_checkpoint, infer_model.load_checked):
        assert "apply_checkpoint_quantization" in inspect.getsource(fn)
