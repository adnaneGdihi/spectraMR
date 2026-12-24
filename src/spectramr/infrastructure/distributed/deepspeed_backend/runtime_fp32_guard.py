"""fp32 non-finite gradient guard for the DeepSpeed step policy.

DeepSpeed's own overflow check is off outside fp16/bf16, so the step policy runs
this check before ``engine.step()``.
"""

from __future__ import annotations

from typing import Any


def _fp32_overflow_check_absent(engine: Any) -> bool:
    """True when DeepSpeed will not check gradients for overflow itself.

    ``engine.py`` enables ``check_grad_overflow`` only for fp16 (and bf16 when
    configured), so fp32 ZeRO never skips a non-finite step.
    """
    return not (engine.fp16_enabled() or engine.bfloat16_enabled())


def _flatten_tensors(obj: Any) -> list[Any]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, list | tuple):
        return [t for item in obj for t in _flatten_tensors(item)]
    return []


def _offloaded_gradients(optimizer: Any) -> list[Any]:
    """The CPU gradient partitions ``optimizer.step`` reads when the optimizer is offloaded."""
    from spectramr.core.device_backend.registry import current_accelerator_backend

    partitions = (
        getattr(optimizer, "fp32_partitioned_groups_flat", None)  # ZeRO-3
        or getattr(optimizer, "single_partition_of_fp32_groups", None)  # ZeRO 1 and 2
        or []
    )
    grads = [p.grad for p in partitions]
    if any(g is None for g in grads):
        raise RuntimeError(
            "fp32 DeepSpeed gradient check: an offloaded partition holds no gradient in "
            "host memory (swapped to NVMe); refusing to step unverified."
        )
    backend = current_accelerator_backend()
    if backend is not None:
        backend.synchronize()  # DeepSpeed fills these buffers with non_blocking copies
    return grads


def _local_gradients(engine: Any) -> list[Any]:
    """The gradients this rank holds after ``engine.backward`` at a boundary.

    Stage 0 keeps the reduced gradients on the module parameters. ZeRO 1-3 step from the
    optimizer's averaged-gradient buffers, or from the CPU partitions when it is offloaded.
    Finding none is an error, never a silent pass.
    """
    if engine.zero_optimization_stage() == 0:
        grads = [p.grad for p in engine.module.parameters() if p.grad is not None]
    elif engine.zero_use_cpu_optimizer():
        grads = _offloaded_gradients(engine.optimizer)
    else:
        buffers = getattr(engine.optimizer, "averaged_gradients", None)
        if buffers is None:
            raise RuntimeError(
                "fp32 DeepSpeed gradient check cannot locate this ZeRO stage's "
                "gradient partitions (optimizer has no averaged_gradients); refusing "
                "to step unverified."
            )
        grads = _flatten_tensors(buffers)
    if not grads:
        raise RuntimeError(
            "fp32 DeepSpeed gradient check found no gradients at an accumulation "
            "boundary; refusing to step unverified."
        )
    return grads


def _raise_if_nonfinite_gradients(engine: Any) -> Any:
    """Raise when any rank holds a non-finite gradient; return the global pre-clip norm.

    One fused norm per (device, dtype) group. The flag and the squared norm share one
    all-reduce, so every rank raises together and the norm costs no extra collective.
    The single ``.item()`` is the deliberate per-optimizer-step host read
    (performance.md, rule 9 exception); the returned norm stays a 0-d device tensor.
    """
    import torch

    from spectramr.infrastructure.training.nonfinite_monitor import process_group_spans_ranks

    by_group: dict[tuple[Any, Any], list[Any]] = {}
    grads = _local_gradients(engine)
    for grad in grads:
        by_group.setdefault((grad.device, grad.dtype), []).append(grad)
    # Offloaded partitions live on the CPU, and NCCL reduces only accelerator tensors,
    # so each group's verdict moves to the engine's device before stacking.
    device = getattr(engine, "device", None) or grads[0].device
    group_norms = [torch.stack(torch._foreach_norm(group)).float() for group in by_group.values()]
    flag = torch.stack([(~torch.isfinite(n)).any().to(device) for n in group_norms]).any()
    squared = torch.stack([n.square().sum().to(device) for n in group_norms]).sum()
    # [non-finite count, squared norm]: SUM serves both, a positive count on any rank raises.
    reduced = torch.stack([flag.to(torch.float32), squared])
    if process_group_spans_ranks():
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
    if reduced[0].item() > 0:
        from spectramr.domain.exceptions import NonFiniteGradientError

        stage = engine.zero_optimization_stage()
        raise NonFiniteGradientError(
            f"Non-finite gradient at optimizer step {engine.global_steps} on at least one "
            f"rank (fp32 DeepSpeed, ZeRO stage {stage}). DeepSpeed's overflow check is off "
            "outside fp16/bf16, so engine.step() would apply NaN to every weight; "
            "refusing to step (check the loss terms and the coil maps)."
        )
    return reduced[1].sqrt()
