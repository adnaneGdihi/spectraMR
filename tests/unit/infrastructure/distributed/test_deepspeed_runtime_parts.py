"""The DeepSpeed runtime helpers keep their behaviour in their split modules."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.distributed.deepspeed_backend import runtime_deepcompile
from spectramr.infrastructure.distributed.deepspeed_backend.runtime_deepcompile import (
    _activate_deepcompile,
    deepcompile_op_build_error,
)
from spectramr.infrastructure.distributed.deepspeed_backend.runtime_fp32_guard import (
    _fp32_overflow_check_absent,
    _raise_if_nonfinite_gradients,
)


def _engine(grad: torch.Tensor) -> SimpleNamespace:
    param = torch.nn.Parameter(torch.zeros(grad.shape))
    param.grad = grad
    return SimpleNamespace(
        module=SimpleNamespace(parameters=lambda: [param]),
        zero_optimization_stage=lambda: 0,
        global_steps=3,
        device=None,
        fp16_enabled=lambda: False,
        bfloat16_enabled=lambda: False,
    )


def test_fp32_guard_returns_global_norm_for_finite_gradients():
    norm = _raise_if_nonfinite_gradients(_engine(torch.tensor([3.0, 4.0])))
    assert float(norm) == pytest.approx(5.0)


def test_fp32_guard_raises_on_nan_gradient():
    from spectramr.domain.exceptions import NonFiniteGradientError

    with pytest.raises(NonFiniteGradientError):
        _raise_if_nonfinite_gradients(_engine(torch.tensor([1.0, float("nan")])))


def test_fp32_check_absent_only_without_half_precision():
    assert _fp32_overflow_check_absent(_engine(torch.ones(1)))


def test_deepcompile_requires_engine_compile():
    cfg = {"compile": {"deepcompile": True}}
    with pytest.raises(RuntimeError, match="no compile"):
        _activate_deepcompile(SimpleNamespace(), cfg)
    calls = []
    _activate_deepcompile(SimpleNamespace(compile=lambda: calls.append(1)), cfg)
    assert calls == [1]


def test_deepcompile_device_asks_the_backend_when_the_model_has_no_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spectramr.infrastructure.distributed.deepspeed_backend.runtime_deepcompile import (
        _deepcompile_device,
    )
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    # The contract reads torch.cuda directly, so a CPU node must also report CUDA present.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    previous = replace_backend(FakeCudaBackend(device_count=2, current=1))
    try:
        assert _deepcompile_device(SimpleNamespace()) == torch.device("cuda", 1)
    finally:
        replace_backend(previous)


def test_a_parameterless_model_is_placed_by_the_accelerated_run_contract() -> None:
    from spectramr.core.compute_device import resolve_torch_device
    from spectramr.core.device_backend import backend_for
    from spectramr.infrastructure.distributed.deepspeed_backend.runtime_deepcompile import (
        _deepcompile_device,
    )

    class _NoParams:
        pass

    decided = torch.device(resolve_torch_device(None, pipeline="deepcompile_runtime").device)
    assert _deepcompile_device(_NoParams()) == backend_for(decided).device(decided.index)


@pytest.fixture
def dc_build(monkeypatch: pytest.MonkeyPatch):
    """Replace the ``dc`` op's compile with a fake, and forget the cached outcome around it."""
    builder = pytest.importorskip("deepspeed.ops.op_builder.dc").DeepCompileBuilder
    deepcompile_op_build_error.cache_clear()
    yield lambda load: monkeypatch.setattr(builder, "load", load)
    deepcompile_op_build_error.cache_clear()


@pytest.mark.parametrize("nccl", [None, "/pip/nccl/include"])
def test_dc_build_adds_the_pip_nccl_header_when_there_is_one(
    dc_build, monkeypatch: pytest.MonkeyPatch, nccl: str | None
) -> None:
    from deepspeed.ops.op_builder.dc import DeepCompileBuilder

    monkeypatch.setattr(runtime_deepcompile, "_pip_nccl_include", lambda: nccl)
    monkeypatch.setattr(DeepCompileBuilder, "include_paths", lambda self: ["csrc"])
    seen = []
    dc_build(lambda self: seen.append(self.include_paths()))
    assert deepcompile_op_build_error() is None
    assert seen == [["csrc", nccl] if nccl else ["csrc"]]


def test_pip_nccl_include_holds_the_header_or_is_absent(tmp_path, monkeypatch) -> None:
    """A package without the header is reported as absent, not as a useless directory."""
    spec = SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec)
    assert runtime_deepcompile._pip_nccl_include() is None
    (tmp_path / "include").mkdir()
    (tmp_path / "include" / "nccl.h").touch()
    assert runtime_deepcompile._pip_nccl_include() == str(tmp_path / "include")


def test_failed_dc_build_keeps_the_compiler_error_and_is_not_retried(dc_build) -> None:
    calls = []

    def _fail(self):
        calls.append(1)
        raise RuntimeError("Error building\n" + "g++ -I/x\n" * 90 + "a.hpp:1: fatal error: nccl.h\n" * 3)

    dc_build(_fail)
    first = deepcompile_op_build_error()
    assert first == "RuntimeError: a.hpp:1: fatal error: nccl.h"
    assert deepcompile_op_build_error() == first and calls == [1]


def test_failed_dc_build_refuses_the_run_before_the_engine_exists(dc_build, monkeypatch) -> None:
    import spectramr.core.compile_capability as compile_capability

    monkeypatch.setattr(runtime_deepcompile, "_deepcompile_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(compile_capability, "compile_backend_for", lambda *a, **k: "inductor")
    dc_build(lambda self: (_ for _ in ()).throw(RuntimeError("no compiler")))
    with pytest.raises(RuntimeError, match="failed to build: RuntimeError: no compiler"):
        runtime_deepcompile._assert_deepcompile_supported(None)
