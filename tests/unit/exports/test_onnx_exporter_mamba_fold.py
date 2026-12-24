"""``ONNXExporter`` applies the Mamba fallback on a deepcopy (SPEC-LIFECYCLE-001 Q8)."""

from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.exports.onnx.onnx_exporter import ONNXExporter
from spectramr.models.blocks.mamba_block import MambaBlock

pytestmark = pytest.mark.unit


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)
        block = MambaBlock.__new__(MambaBlock)
        nn.Module.__init__(block)
        block.use_official = True
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_the_exported_copy_uses_the_fallback_and_the_source_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(
        torch.onnx, "export", lambda model, *a, **k: seen.append(model.block.use_official)
    )
    source = _Toy()
    ONNXExporter().export(source, tmp_path / "m.onnx", input_sample=torch.zeros(1, 8))
    assert seen == [False]
    assert source.block.use_official is True


def test_an_official_kernel_block_without_fallback_layers_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # EdgeExporter's patch only flipped the flag; the fallback layers never exist on this path.
    monkeypatch.setattr(torch.onnx, "export", lambda model, args, *a, **k: model.block(args[0]))
    with pytest.raises(RuntimeError, match="no Gated-Conv\\+GRU fallback layers"):
        ONNXExporter().export(_Toy(), tmp_path / "m.onnx", input_sample=torch.zeros(1, 4, 8))
