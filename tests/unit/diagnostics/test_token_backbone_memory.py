"""The memory script's GPU-only contract: it refuses a CUDA-less host before reading the YAML."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

from spectramr.core.compute_device import AcceleratorRequiredError

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "diagnostics"
    / "token_backbone_memory.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("token_backbone_memory", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("force_cpu", [None, "true"])
def test_refuses_without_cuda_even_under_force_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, force_cpu: str | None
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if force_cpu is None:
        monkeypatch.delenv("FORCE_CPU", raising=False)
    else:
        monkeypatch.setenv("FORCE_CPU", force_cpu)
    argv = [
        "--config",
        str(tmp_path / "absent.yaml"),
        "--batch",
        "4",
        "--out",
        str(tmp_path / "m.json"),
    ]
    with pytest.raises(AcceleratorRequiredError):
        _load().main(argv)
    assert not (tmp_path / "m.json").exists()


def test_checkpointing_list_rejects_an_unknown_item() -> None:
    mod = _load()
    assert mod.parse_checkpointing("on,off") == [True, False]
    with pytest.raises(Exception, match="on/off"):
        mod.parse_checkpointing("on,maybe")
