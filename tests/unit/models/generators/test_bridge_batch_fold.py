"""``FourierBridgeNetwork.forward`` declares its depth fold around the backbone call.

A tiny bridge (2 channels, features (8, 16)) is built on CPU and its backbone replaced
by a stub that records ``current_batch_fold()``; the embedding capture then averages
the folded rows back to one per sample.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from spectramr.config.schemas.logging_diagnostics import LoggingDiagnosticsConfigSchema
from spectramr.infrastructure.training.bottleneck_embeddings import BottleneckEmbeddings
from spectramr.models.generators.kspace_cold_diffusion_generator import FourierBridgeNetwork
from spectramr.models.interfaces.bottleneck import current_batch_fold
from spectramr.models.reconstruction.unet import UNetConfig


class _StubBackbone(nn.Module):
    """Records the declared fold; its bottleneck sees the input as is."""

    def __init__(self) -> None:
        super().__init__()
        self.mid = nn.Identity()
        self.folds: list[int] = []

    def bottleneck_module(self) -> nn.Module:
        return self.mid

    def bottleneck_layout(self) -> str:
        return "real"

    def forward(self, x: torch.Tensor, **_kwargs) -> torch.Tensor:
        self.folds.append(current_batch_fold())
        return self.mid(x)


def _bridge() -> tuple[FourierBridgeNetwork, _StubBackbone]:
    bridge = FourierBridgeNetwork(
        UNetConfig(in_channels=2, out_channels=2, features=(8, 16), depth=2)
    )
    stub = _StubBackbone()
    bridge.backbone = stub
    return bridge.eval(), stub


def test_a_volume_runs_under_its_depth_fold_and_unfolds_to_one_row(tmp_path: Path) -> None:
    bridge, stub = _bridge()
    batch, depth = 3, 4
    x = torch.randn(batch, 2, 16, 16, depth)
    diag = LoggingDiagnosticsConfigSchema.model_validate({"embeddings": {"enabled": True}})
    cfg = SimpleNamespace(logging=SimpleNamespace(diagnostics=diag))
    capture = BottleneckEmbeddings.from_config(cfg, tmp_path, bridge, is_main=True)
    session = capture.begin_pass("val", 1)
    with torch.no_grad(), session.window():
        bridge(x)
    assert stub.folds == [depth]
    assert current_batch_fold() == 1
    session.add({"input": x}, batch)
    with np.load(session.finish(), allow_pickle=False) as z:
        assert z["features"].shape[0] == batch


def test_no_fold_is_declared_while_dynamo_traces(monkeypatch) -> None:
    bridge, stub = _bridge()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        bridge(torch.randn(1, 2, 16, 16, 3))
    assert stub.folds == [1]


def test_a_slice_batch_declares_no_fold() -> None:
    bridge, stub = _bridge()
    with torch.no_grad():
        bridge(torch.randn(2, 2, 16, 16))
    assert stub.folds == [1]
