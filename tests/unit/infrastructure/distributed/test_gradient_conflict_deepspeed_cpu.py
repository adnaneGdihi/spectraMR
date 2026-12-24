"""Gradient-conflict recorder under DeepSpeed ZeRO-0/1/2 on two CPU gloo ranks, fp32.

The CPU half of the DeepSpeed parity plan, ahead of ``test_gradient_conflict_parallel_gpu.py``
on the cluster. Harness, settings and pass criteria: ``_gradient_conflict_parity``.

DeepSpeed 0.19.6 hooks every autograd traversal of the engine's graph, so the recorder's
per-term ``torch.autograd.grad`` runs the engine's backward prologue/epilogue as well. No
stage is admissible yet; each variant is a strict xfail naming what it does instead.
"""

from __future__ import annotations

import pytest
import torch
from torch.multiprocessing import ProcessRaisedException

from spectramr.infrastructure.distributed.deepspeed_backend.runtime import deepspeed_available
from tests.unit.infrastructure.distributed import _gradient_conflict_parity as parity

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not deepspeed_available(), reason="needs the [deepspeed] extra"),
]

VARIANTS = {
    f"zero{stage}_accum{accum}": (
        {"backend": "deepspeed", "dist": "gloo", "zero_stage": stage},
        accum,
    )
    for stage in (0, 1, 2)
    for accum in (1, 2)
}

_PROLOGUE = (
    "ZeRO-0: the recorder's autograd.grad enters DeepSpeed's backward prologue hook, which "
    "raises 'Direct calls to tensor.backward() are not supported' on the armed step"
)
_EPILOGUE = (
    "the recorder's autograd.grad fires DeepSpeed's post-backward hook, which reduces the IPG "
    "bucket mid-closure; the armed step dies with IndexError in reduce_ipg_grads"
)
CRASHES = {
    "zero0_accum1": _PROLOGUE,
    "zero0_accum2": _PROLOGUE,
    "zero1_accum1": _EPILOGUE,
    "zero2_accum1": _EPILOGUE,
    "zero2_accum2": _EPILOGUE,
}
DRIFTS = {
    "zero1_accum2": "armed weights drift by 2.0e-2 at step 0 (one Adam lr step) and 5.3e-2 "
    "by step 2 (max|w| 0.25); both ranks drift identically",
}


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def result(request, tmp_path_factory):
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    variant, accum = VARIANTS[request.param]
    try:
        return parity.run(variant, accum, str(tmp_path_factory.mktemp(request.param)))
    except ProcessRaisedException as exc:  # the test raises it, so the xfail can match it
        return exc


def _completed(request, result):
    variant = request.node.callspec.params["result"]
    if variant in CRASHES:
        request.applymarker(
            pytest.mark.xfail(strict=True, raises=ProcessRaisedException, reason=CRASHES[variant])
        )
    if isinstance(result, Exception):
        raise result
    return variant, result


def test_armed_steps_leave_the_weights_bit_identical(request, result) -> None:
    variant, result = _completed(request, result)
    if variant in DRIFTS:
        request.applymarker(
            pytest.mark.xfail(strict=True, raises=AssertionError, reason=DRIFTS[variant])
        )
    parity.assert_bit_identical(result)


def test_recorder_fired_on_every_micro_batch(request, result) -> None:
    """Parity means nothing if the armed run never recorded (both ranks append today)."""
    _, result = _completed(request, result)
    assert len(result.rows) >= result.expected_rows
