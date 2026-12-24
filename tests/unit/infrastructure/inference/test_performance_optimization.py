"""Diffusion sampling runs in the precision the arm declared, float32 otherwise."""

import pytest
import torch

from spectramr.infrastructure.inference.diffusion_inference_strategy import (
    _declared_autocast_dtype,
)
from spectramr.infrastructure.inference.performance_optimization import (
    InferencePerformanceOptimizer,
)


def test_optimizer_is_float32_without_a_declared_dtype() -> None:
    opt = InferencePerformanceOptimizer(torch.device("cpu"), {})
    assert opt.autocast_dtype is None
    assert opt.autocast_enabled is False


def test_optimize_model_keeps_the_declared_dtype() -> None:
    opt = InferencePerformanceOptimizer(torch.device("cpu"), {}, autocast_dtype=torch.bfloat16)
    opt.optimize_model(torch.nn.Identity())
    assert opt.autocast_dtype is torch.bfloat16
    assert opt.autocast_enabled is False  # CPU device: no CUDA autocast


@pytest.mark.parametrize(
    ("precision", "expected"),
    [
        (None, None),
        ({"enabled": False, "dtype": "float16"}, None),
        ({"enabled": True, "dtype": None}, torch.float16),
        ({"enabled": True, "dtype": "bfloat16"}, torch.bfloat16),
        ({"enabled": True, "dtype": "float32"}, None),
    ],
)
def test_declared_autocast_dtype_follows_optimization_precision(precision, expected) -> None:
    config = {"optimization": {"precision": precision}} if precision is not None else {}
    assert _declared_autocast_dtype(config) is expected


def _run_once(device: torch.device) -> list[float]:
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    fake = FakeCudaBackend()
    original = replace_backend(fake)
    try:
        opt = InferencePerformanceOptimizer(device, {})
        opt.run_optimized_inference(lambda x, t: x, torch.zeros(1, 1, 4, 4), 0)
        return list(opt.memory_usage), fake.allocated
    finally:
        replace_backend(original)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_inference_memory_is_read_from_the_optimizers_own_device_backend() -> None:
    usage, allocated = _run_once(torch.device("cuda", 0))
    assert usage == [allocated / 1024**3]


def test_a_cpu_optimizer_never_records_the_accelerators_memory() -> None:
    usage, _ = _run_once(torch.device("cpu"))
    assert usage == []


def test_autocast_enabled_on_an_accelerator_device() -> None:
    opt = InferencePerformanceOptimizer(torch.device("cuda", 0), {}, autocast_dtype=torch.bfloat16)
    assert opt.autocast_enabled is True


def test_autocast_on_an_unverified_device_type_raises_instead_of_running(monkeypatch) -> None:
    """MPS autocast is not verified; the optimizer must say so, never run it silently."""
    import pytest

    from spectramr.core.device_backend import backend_for

    with pytest.raises(NotImplementedError, match="MPS autocast and GradScaler"):
        backend_for("mps").autocast_device_type()
