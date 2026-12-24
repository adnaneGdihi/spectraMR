"""The fp32 backend-precision policy: TF32 for cuBLAS matmuls and cuDNN convolutions.

One owner for the three process-global flags that decide whether a float32 run is
true fp32. ``optimization.precision.allow_tf32`` / ``float32_matmul_precision``
declare the policy; :func:`apply_fp32_precision` writes it and reads it back, and
:func:`fp32_precision_state` is the readback that provenance stamps.

The matmul precision is written only through ``torch.set_float32_matmul_precision``.
Mixing it with the legacy ``torch.backends.cuda.matmul.allow_tf32`` setter can leave
torch in a state where ``torch.get_float32_matmul_precision()`` raises (observed on
torch 2.13 under ``"medium"``), so ``matmul.allow_tf32`` is only ever read here.

Pure torch, no GPU needed: the flags can be written and read on a CPU-only host.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from typing import Any

import torch

from spectramr.core.device_backend import accelerator_backends

__all__ = [
    "FP32_MATMUL_PRECISIONS",
    "Fp32PrecisionMismatchError",
    "apply_fp32_precision",
    "assert_fp32_precision",
    "expected_fp32_precision_state",
    "fp32_precision_state",
    "strict_fp32",
]

#: Legal values of ``torch.set_float32_matmul_precision``.
FP32_MATMUL_PRECISIONS: tuple[str, ...] = ("highest", "high", "medium")


class Fp32PrecisionMismatchError(RuntimeError):
    """The backend precision flags do not match what the configuration declared."""


def fp32_precision_state() -> dict[str, Any]:
    """Read the three backend flags as torch currently holds them.

    ``float32_matmul_precision`` is ``None`` when torch refuses to report it (the
    mixed legacy/new API state), which no declared policy can match.
    """
    try:
        matmul_precision: str | None = torch.get_float32_matmul_precision()
    except RuntimeError:
        matmul_precision = None
    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": matmul_precision,
    }


def expected_fp32_precision_state(
    allow_tf32: bool, float32_matmul_precision: str
) -> dict[str, Any]:
    """The readback a correctly applied ``(allow_tf32, float32_matmul_precision)`` gives."""
    return {
        "matmul_allow_tf32": bool(allow_tf32),
        "cudnn_allow_tf32": bool(allow_tf32),
        "float32_matmul_precision": float32_matmul_precision,
    }


def assert_fp32_precision(allow_tf32: bool, float32_matmul_precision: str) -> dict[str, Any]:
    """Raise unless the backend flags match the declared policy; return the readback."""
    applied = fp32_precision_state()
    expected = expected_fp32_precision_state(allow_tf32, float32_matmul_precision)
    if applied != expected:
        raise Fp32PrecisionMismatchError(
            "fp32 backend precision does not match optimization.precision: "
            f"declared {expected}, torch holds {applied}. A coherent policy is "
            "allow_tf32=false with float32_matmul_precision='highest', or "
            "allow_tf32=true with 'high' or 'medium'."
        )
    return applied


def apply_fp32_precision(allow_tf32: bool, float32_matmul_precision: str) -> dict[str, Any]:
    """Write the policy to torch, read it back and raise on any mismatch."""
    if float32_matmul_precision not in FP32_MATMUL_PRECISIONS:
        raise ValueError(
            f"float32_matmul_precision must be one of {list(FP32_MATMUL_PRECISIONS)}, "
            f"got {float32_matmul_precision!r}"
        )
    torch.set_float32_matmul_precision(float32_matmul_precision)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    return assert_fp32_precision(allow_tf32, float32_matmul_precision)


def autocast_off(
    device: torch.Tensor | torch.device | str | None = None,
) -> AbstractContextManager[None]:
    """Switch autocast off for ``device``'s own type, or for every type this process can autocast.

    Autocast is per device type: ``autocast("cuda", enabled=False)`` leaves a CPU bfloat16
    autocast running, so an FFT guarded that way is not fp32 on CPU. With a tensor or device
    the guard covers exactly that type and is the bare ``torch.amp.autocast`` object, which costs
    what the old hardcoded guard did and stays traceable by ``torch.compile``; with none (a region
    that mixes devices, or none in hand) it covers the CPU and every accelerator backend. A
    ``meta`` tensor has no autocast.
    """
    if device is None:
        return _autocast_off_everywhere()
    target = device.device if isinstance(device, torch.Tensor) else torch.device(device)
    if target.type == "meta":
        return nullcontext()
    guard: AbstractContextManager[None] = torch.amp.autocast(target.type, enabled=False)
    return guard


@contextmanager
def _autocast_off_everywhere() -> Iterator[None]:
    types = ["cpu", *(backend.device_type for backend in accelerator_backends())]
    with ExitStack() as stack:
        for device_type in dict.fromkeys(types):
            stack.enter_context(torch.amp.autocast(device_type, enabled=False))
        yield


@contextmanager
def strict_fp32() -> Iterator[None]:
    """Run a block in true fp32 and restore the previous precision on exit.

    A scoped override of the process policy, not a second owner of it.
    """
    previous_matmul = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_matmul)
        torch.backends.cudnn.allow_tf32 = previous_cudnn
