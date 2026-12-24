"""``AMPMiddleware``: the scaler follows the middleware's own device type, never CUDA by default."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.middleware import AMPMiddleware


def test_the_device_type_is_required() -> None:
    with pytest.raises(TypeError, match="device_type"):
        AMPMiddleware()  # type: ignore[call-arg]


def test_a_cpu_middleware_gets_a_cpu_scaler() -> None:
    middleware = AMPMiddleware("cpu", dtype=torch.bfloat16, enabled=True)
    assert middleware.scaler is not None
    assert middleware.scaler._device == "cpu"


def test_a_disabled_middleware_builds_no_scaler() -> None:
    assert AMPMiddleware("cpu", enabled=False).scaler is None
