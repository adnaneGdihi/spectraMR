"""Stage-0 DeepSpeed clipping is refused for a model with a 0-dim trainable parameter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.distributed.deepspeed_backend import runtime
from spectramr.infrastructure.distributed.deepspeed_backend.scalar_clip_guard import (
    refuse_scalar_params_under_fp32_clipping,
)


class _Scalar(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 2, 1)
        self.step_size = torch.nn.Parameter(torch.tensor(0.1))


_CLIP0 = {"gradient_clipping": 1.0, "zero_optimization": {"stage": 0}}


def test_stage0_fp32_clipping_with_a_scalar_parameter_raises():
    with pytest.raises(ValueError, match="step_size"):
        refuse_scalar_params_under_fp32_clipping(_CLIP0, _Scalar())


@pytest.mark.parametrize(
    "config",
    [
        {"gradient_clipping": 0.0, "zero_optimization": {"stage": 0}},
        {"gradient_clipping": 1.0, "zero_optimization": {"stage": 2}},
        {**_CLIP0, "bf16": {"enabled": True}},
        {**_CLIP0, "fp16": {"enabled": True}},
    ],
    ids=["no_clip", "zero2", "bf16", "fp16"],
)
def test_paths_that_clip_a_flat_buffer_are_allowed(config):
    refuse_scalar_params_under_fp32_clipping(config, _Scalar())


def test_a_frozen_scalar_or_a_shaped_one_is_allowed():
    model = _Scalar()
    model.step_size.requires_grad_(False)
    refuse_scalar_params_under_fp32_clipping(_CLIP0, model)
    model.step_size = torch.nn.Parameter(torch.tensor([0.1]))
    refuse_scalar_params_under_fp32_clipping(_CLIP0, model)


def test_engine_construction_refuses_before_deepspeed_initialize(monkeypatch):
    called = []
    fake = SimpleNamespace(initialize=lambda **kw: called.append(1))
    monkeypatch.setattr(runtime, "require_deepspeed", lambda: fake)
    model = _Scalar()
    with pytest.raises(ValueError, match="ZeRO stage 0"):
        runtime.initialize_deepspeed_engine(
            model=model,
            optimizer=torch.optim.AdamW(model.parameters()),
            lr_scheduler=None,
            config=dict(_CLIP0),
        )
    assert called == []
