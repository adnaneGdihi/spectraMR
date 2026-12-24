"""Gradient-conflict recorder under NCCL DDP and FSDP2 (admitted), DeepSpeed ZeRO-0/1/2 (refused).

Two CUDA devices of one family; DeepSpeed variants also need the ``[deepspeed]`` extra.
Every DeepSpeed variant is a strict xfail: the CPU evidence in
``test_gradient_conflict_deepspeed_cpu.py`` shows the engine's backward hooks firing on the
recorder's ``autograd.grad``, and ``gradient_conflict_admissibility`` refuses ``deepspeed``.
Harness and pass criteria: ``_gradient_conflict_parity``. From dev::

    pytest tests/unit/infrastructure/distributed/test_gradient_conflict_parallel_gpu.py -v
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.distributed.deepspeed_backend.runtime import deepspeed_available
from tests.unit.infrastructure.distributed import _gradient_conflict_parity as parity

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < parity.WORLD,
        reason="needs two CUDA devices",
    ),
]

_NEEDS_DS = pytest.mark.skipif(not deepspeed_available(), reason="needs the [deepspeed] extra")
VARIANTS = {
    "ddp_accum1": ({"backend": "ddp", "dist": "nccl"}, 1),
    "ddp_accum2": ({"backend": "ddp", "dist": "nccl"}, 2),
    "zero2_accum1": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 2}, 1),
    "zero2_accum2": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 2}, 2),
    "zero1_accum1": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 1}, 1),
    "zero1_accum2": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 1}, 2),
    "zero0_accum1": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 0}, 1),
    "zero0_accum2": ({"backend": "deepspeed", "dist": "nccl", "zero_stage": 0}, 2),
}
VARIANTS.update(
    (f"fsdp_{sharding}_accum{accum}", ({"backend": "fsdp", "dist": "nccl", "sharding": sharding}, accum))
    for sharding in ("full_shard", "shard_grad_op", "no_shard")
    for accum in (1, 2)
)


_EVIDENCE = (
    "DeepSpeed's engine hooks fire on the recorder's autograd.grad "
    "(test_gradient_conflict_deepspeed_cpu.py); refused by gradient_conflict_admissibility"
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(k, marks=_NEEDS_DS) if v[0]["backend"] == "deepspeed" else k
        for k, v in sorted(VARIANTS.items())
    ],
)
def result(request, tmp_path_factory):
    variant, accum = VARIANTS[request.param]
    try:
        return parity.run(variant, accum, str(tmp_path_factory.mktemp(request.param)))
    except Exception as exc:  # re-raised in the test so the xfail below can match it
        return exc


def _completed(request, result, strict=True):
    variant, _ = VARIANTS[request.node.callspec.params["result"]]
    if variant["backend"] == "deepspeed":
        request.applymarker(pytest.mark.xfail(strict=strict, reason=_EVIDENCE))
    if isinstance(result, Exception):
        raise result
    return result


def test_armed_steps_leave_the_weights_bit_identical(request, result) -> None:
    parity.assert_bit_identical(_completed(request, result))


def test_rows_are_written_once_by_rank_zero(request, result) -> None:
    parity.assert_rank0_rows(
        _completed(request, result, strict=False)
    )  # ZeRO-1 drift still writes rows
