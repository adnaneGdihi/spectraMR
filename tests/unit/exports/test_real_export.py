"""A real export: tiny model to ONNX to onnxruntime on CPU, numerically close to torch.

Skipped only when an export package is absent; set ``SPECTRAMR_REQUIRE_EXPORT_EXTRA=1`` to make
absence a failure (see ``test_complex_io.py``).
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.exports.onnx import ONNXExporter

pytestmark = pytest.mark.unit


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 3, padding=1)
        self.act = nn.GELU()
        self.out = nn.Conv2d(4, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.conv(x)))


def test_onnx_graph_run_by_onnxruntime_matches_torch(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    torch.manual_seed(0)
    model, x = _Tiny().eval(), torch.randn(2, 2, 8, 8)
    path = ONNXExporter(opset_version=17).export(model, tmp_path / "tiny.onnx", input_sample=x)
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (got,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    with torch.no_grad():
        want = model(x)
    torch.testing.assert_close(torch.from_numpy(got), want, rtol=1e-4, atol=1e-5)
    # the batch axis is dynamic: a different batch size runs on the same graph
    (got3,) = session.run(None, {session.get_inputs()[0].name: torch.randn(3, 2, 8, 8).numpy()})
    assert got3.shape == (3, 2, 8, 8)
