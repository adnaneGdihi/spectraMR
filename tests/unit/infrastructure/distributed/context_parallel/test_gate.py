"""The context-parallel equivalence probe runs in true fp32 and restores the policy."""

from __future__ import annotations

import torch

from spectramr.core.fp32_precision import apply_fp32_precision, fp32_precision_state
from spectramr.infrastructure.distributed.context_parallel import gate


def test_verify_backbone_runs_strict_fp32_and_restores(monkeypatch) -> None:
    seen = {}

    def _verify(backbone, plan, group):
        seen.update(fp32_precision_state())
        return [], 0.0

    monkeypatch.setattr(gate, "_verify", _verify)
    try:
        apply_fp32_precision(True, "medium")
        assert gate.verify_backbone(None, None, None) == ([], 0.0)
        assert seen == {
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "float32_matmul_precision": "highest",
        }
        assert torch.get_float32_matmul_precision() == "medium"
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        apply_fp32_precision(False, "highest")
