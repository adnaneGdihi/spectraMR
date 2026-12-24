"""Dynamic INT8 export, reached through ``spectramr export`` (SPEC-LIFECYCLE-001 Q8 fold)."""

import argparse
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.cli.commands import export as export_cmd
from spectramr.exports.int8_dynamic import export_int8_dynamic

pytestmark = pytest.mark.unit


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_the_artifact_holds_quantized_linear_weights_and_the_source_is_unchanged(
    tmp_path: Path,
) -> None:
    model = _Toy()
    out = export_int8_dynamic(model, tmp_path / "sub" / "m.pt")
    saved = torch.load(out)
    assert any("_packed_params" in k for k in saved["state_dict"])
    assert "DynamicQuantizedLinear" in saved["model_repr"]
    assert isinstance(model.fc, nn.Linear) and not hasattr(model.fc, "_packed_params")


def test_spectramr_export_reaches_dynamic_int8(tmp_path: Path, monkeypatch) -> None:
    import spectramr.infrastructure.checkpointing.restore as restore
    import spectramr.infrastructure.training.builders.model_builder as mb
    import spectramr.infrastructure.validation.inference_settings as inf
    import spectramr.shared.utils.data_utils as du

    class _Builder:
        def __init__(self, *a: object) -> None: ...
        def build_generator(self):
            return self

        def validate(self):
            return self

        def build(self):
            return {"generator": _Toy()}

    monkeypatch.setattr(inf, "resolve_inference_settings", lambda *a, **k: (object(), None))
    monkeypatch.setattr(export_cmd, "_apply_log_level", lambda c: None)
    monkeypatch.setattr(mb, "ModelBuilder", _Builder)
    monkeypatch.setattr(restore, "weights", lambda *a, **k: None)
    monkeypatch.setattr(du, "get_sample_batch", lambda *a, **k: torch.zeros(1, 8))
    ckpt = tmp_path / "best.pt"
    args = argparse.Namespace(model=ckpt, config="x.yaml", format="int8_dynamic")
    assert export_cmd.export(args) == 0
    assert "model_repr" in torch.load(tmp_path / "best.int8_dynamic.pt")


def test_the_int8_path_is_requested_only_by_its_format(tmp_path: Path) -> None:
    assert export_cmd.int8_output_path(tmp_path / "m.pt", "onnx") is None
    assert export_cmd.int8_output_path(tmp_path / "m.pt", "int8_dynamic") == (
        tmp_path / "m.int8_dynamic.pt"
    )


def test_the_edge_exporter_module_is_gone() -> None:
    assert importlib.util.find_spec("spectramr.infrastructure.inference.edge_export") is None
