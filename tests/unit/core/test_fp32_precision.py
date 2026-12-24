"""The fp32 backend-precision owner: apply, read back, raise, and scoped override.

CPU-only: the cuBLAS/cuDNN TF32 flags are process globals torch lets a CPU host
write and read.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.core.fp32_precision import (
    Fp32PrecisionMismatchError,
    apply_fp32_precision,
    assert_fp32_precision,
    fp32_precision_state,
    strict_fp32,
)

FP32 = {
    "matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
    "float32_matmul_precision": "highest",
}


@pytest.fixture(autouse=True)
def _restore_precision():
    """Leave the process in true fp32, whatever a test did."""
    yield
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def test_default_policy_turns_off_torchs_cudnn_tf32() -> None:
    """torch starts with cuDNN TF32 ON; the fp32 policy must write it off."""
    torch.backends.cudnn.allow_tf32 = True
    assert apply_fp32_precision(False, "highest") == FP32
    assert fp32_precision_state() == FP32


@pytest.mark.parametrize("matmul_precision", ["high", "medium"])
def test_opt_in_tf32_reaches_both_backends(matmul_precision: str) -> None:
    applied = apply_fp32_precision(True, matmul_precision)
    assert applied == {
        "matmul_allow_tf32": True,
        "cudnn_allow_tf32": True,
        "float32_matmul_precision": matmul_precision,
    }


def test_incoherent_pair_is_refused_by_the_readback() -> None:
    """torch couples matmul TF32 to the precision, so 'high' cannot read back as fp32."""
    with pytest.raises(Fp32PrecisionMismatchError):
        apply_fp32_precision(False, "high")


def test_illegal_matmul_precision_raises() -> None:
    with pytest.raises(ValueError, match="float32_matmul_precision"):
        apply_fp32_precision(False, "low")


def test_planted_cudnn_flip_is_caught() -> None:
    """Planted violation: a second writer flips cuDNN TF32 behind the policy's back."""
    apply_fp32_precision(False, "highest")
    torch.backends.cudnn.allow_tf32 = True
    with pytest.raises(Fp32PrecisionMismatchError, match="cudnn_allow_tf32"):
        assert_fp32_precision(False, "highest")


def test_planted_legacy_matmul_writer_is_caught() -> None:
    """Planted violation: the legacy matmul setter under 'medium' leaves torch unable
    to report its precision; that is a mismatch, not a bare RuntimeError."""
    apply_fp32_precision(True, "medium")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = True
    with pytest.raises(Fp32PrecisionMismatchError):
        assert_fp32_precision(True, "medium")


@pytest.mark.parametrize("matmul_precision", ["high", "medium"])
def test_strict_fp32_restores_the_policy(matmul_precision: str) -> None:
    apply_fp32_precision(True, matmul_precision)
    with strict_fp32():
        assert fp32_precision_state() == FP32
    assert_fp32_precision(True, matmul_precision)


def test_strict_fp32_restores_on_exception() -> None:
    apply_fp32_precision(True, "high")
    with pytest.raises(KeyError), strict_fp32():
        raise KeyError("boom")
    assert_fp32_precision(True, "high")


class TestAutocastOff:
    """autocast is per device type: the guard must name the device it protects."""

    def test_a_cuda_named_guard_does_not_stop_a_cpu_autocast(self) -> None:
        x = torch.randn(4, 4)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), torch.amp.autocast("cuda", enabled=False):
            assert (x @ x).dtype == torch.bfloat16  # the failure autocast_off exists to prevent

    def test_the_tensors_own_type_is_switched_off(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        x = torch.randn(4, 4)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), autocast_off(x):
            assert (x @ x).dtype == torch.float32
        assert torch.is_autocast_enabled("cpu") is False

    def test_no_argument_switches_off_the_cpu_and_every_available_accelerator(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        x = torch.randn(4, 4)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), autocast_off():
            assert (x @ x).dtype == torch.float32

    def test_the_previous_autocast_state_comes_back(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with autocast_off("cpu"):
                assert torch.is_autocast_enabled("cpu") is False
            assert torch.is_autocast_enabled("cpu") is True

    def test_a_meta_tensor_has_no_autocast_to_switch_off(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        with autocast_off(torch.empty(2, device="meta")):
            pass


class TestAutocastOffStaysTraceable:
    """The guard sits on every FFT; a generator-based one broke ``torch.compile`` there."""

    def test_the_guard_for_a_tensor_is_the_bare_autocast_object(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        guard = autocast_off(torch.randn(2))
        assert isinstance(guard, torch.amp.autocast)

    def test_a_function_using_it_compiles_without_a_graph_break(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        def fn(x: torch.Tensor) -> torch.Tensor:
            with autocast_off(x):
                return torch.fft.fft(x).abs()

        x = torch.randn(8)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        assert torch.equal(compiled(x), fn(x))

    def test_the_no_argument_form_still_switches_off_every_type(self) -> None:
        from spectramr.core.fp32_precision import autocast_off

        x = torch.randn(4, 4)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16), autocast_off():
            assert (x @ x).dtype == torch.float32
