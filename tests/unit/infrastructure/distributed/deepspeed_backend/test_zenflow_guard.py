"""ZenFlow at ZeRO-3 is refused by name on convolution weights, and only there."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.distributed.deepspeed_backend import runtime
from spectramr.infrastructure.distributed.deepspeed_backend.zenflow_guard import (
    refuse_zenflow_on_conv_weights,
)

pytestmark = pytest.mark.unit


def _config(stage: int, zenflow: bool) -> dict:
    zero: dict = {"stage": stage}
    if zenflow:
        zero["zenflow"] = {"topk_ratio": 0.1}
    return {"zero_optimization": zero}


def test_a_convolution_is_refused_by_name() -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3), torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match=r"0\.weight \(4, 2, 3, 3\).*zero_stage: 2"):
        refuse_zenflow_on_conv_weights(_config(3, True), model)


def test_a_frozen_convolution_is_refused_too() -> None:
    model = torch.nn.Conv2d(2, 4, 3).requires_grad_(False)
    with pytest.raises(ValueError, match="ZenFlow under ZeRO-3"):
        refuse_zenflow_on_conv_weights(_config(3, True), model)


@pytest.mark.parametrize(("stage", "zenflow"), [(3, False), (2, True), (1, True)])
def test_other_settings_accept_a_convolution(stage: int, zenflow: bool) -> None:
    refuse_zenflow_on_conv_weights(_config(stage, zenflow), torch.nn.Conv2d(2, 4, 3))


def test_a_linear_model_is_accepted() -> None:
    refuse_zenflow_on_conv_weights(_config(3, True), torch.nn.Linear(4, 4))


def test_the_engine_builder_calls_it_before_deepspeed(monkeypatch) -> None:
    class _DeepSpeed:
        @staticmethod
        def initialize(**_: object) -> None:
            raise AssertionError("deepspeed.initialize was reached")

    monkeypatch.setattr(runtime, "require_deepspeed", lambda: _DeepSpeed)
    with pytest.raises(ValueError, match="ZenFlow under ZeRO-3"):
        runtime.initialize_deepspeed_engine(
            model=torch.nn.Conv2d(2, 4, 3),
            optimizer=None,
            lr_scheduler=None,
            config=_config(3, True),
        )
