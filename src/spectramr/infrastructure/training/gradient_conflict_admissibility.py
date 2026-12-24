"""Whether the loss-term gradient-conflict recorder may run under a parallel configuration.

The decision is one pure function of plain values (no torch, no process group, no I/O) so
it can be modelled and proved on its own; :func:`gradient_conflict_admission` is the one
adapter from the run's settings and the live world size to its arguments.

Every rank measures (symmetric), so a collective that a backend runs inside the
recorder's extra backwards is paired across ranks; ``writer_rank`` alone writes. Evidence:
``torch.autograd.grad`` with parameter inputs fires no DDP reducer hook (#4046); under
FSDP2 each extra backward re-gathers the units it reaches and reduce-scatters nothing
(``.grad`` stays empty); two-rank gloo DDP and FSDP2 (full_shard, shard_grad_op,
no_shard) steps are bit-identical armed vs unarmed. NCCL runs are admitted pending the
GPU parity run. DeepSpeed is refused at every ZeRO stage and world size: its engine hooks
every autograd traversal, so the extra backwards crash or corrupt the step
(``test_gradient_conflict_deepspeed_cpu.py``). The per-term gradients are rank-local (each
rank's batch share, never reduced) and labelled so. Every other shape is refused with its
own reason. :func:`unsafe_backward_modules` is the module-level half: it finds backward
hooks in the measured scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "REASONS",
    "Admission",
    "gradient_conflict_admissibility",
    "gradient_conflict_admission",
    "single_process_admission",
    "unsafe_backward_modules",
]

#: The rank that writes; every rank measures (symmetric), so their collectives pair.
WRITER_RANK = 0

#: One reason per refused shape, keyed for the differential tests; each names its config key.
REASONS: dict[str, str] = {
    "world_size": "the world size must be at least 1",
    "tensor_parallel": (
        "parallel.mesh.tensor > 1 shards parameters across ranks, so a rank-local gradient "
        "is a shard of a term gradient; no parity test covers it"
    ),
    "pipeline_parallel": (
        "parallel.mesh.pipeline > 1 splits the model into stages, so no rank holds a whole "
        "term gradient; no parity test covers it"
    ),
    "context_parallel": (
        "parallel.mesh.context > 1 splits the token sequence across ranks, so each rank's "
        "term gradient covers part of a sample; no parity test covers it"
    ),
    "spatial_parallel": (
        "parallel.mesh.spatial > 1 depth-splits the volume across ranks, so each rank's "
        "term gradient covers part of a sample; no parity test covers it"
    ),
    "sync_batch_norm": (
        "parallel.sync_batch_norm=true: SyncBatchNorm all-reduces in backward, so a per-term "
        "gradient mixes every rank's batch and is not rank-local; no parity test covers it"
    ),
    "compile_multi_rank": (
        "optimization.compile.enabled=true under a multi-rank ddp or deepspeed run: "
        "DDP's DDPOptimizer splits the compiled graph at bucket boundaries, and the "
        "extra autograd.grad through a compiled backward has no parity test"
    ),
    "none_multi_rank": (
        "parallel.strategy='none' under a process group of more than one rank: the "
        "declared strategy does not match the launch"
    ),
    "dp": (
        "parallel.strategy='dp' (DataParallel replicas) has no parity test of the extra "
        "autograd.grad calls through its broadcast and gather"
    ),
    "ddp_static_graph": (
        "parallel.static_graph=true: DDP's _DDPSink queues the delayed all-reduce on the "
        "first backward that reaches it, which on a sampled step is the recorder's "
        "autograd.grad, so the ranks diverge (#4046)"
    ),
    "fsdp_sharding_missing": "parallel.strategy='fsdp' needs parallel.fsdp.sharding_strategy",
    "fsdp_hybrid_shard": (
        "parallel.fsdp.sharding_strategy='hybrid_shard' adds a replicate all-reduce to every "
        "shard group; no parity test covers it (it needs four ranks)"
    ),
    "fsdp_sharding_unknown": "parallel.fsdp.sharding_strategy is not one of the four FSDP2 modes",
    "fsdp_cpu_offload": "parallel.fsdp.cpu_offload=true: the offloaded gradient path is untested",
    "fsdp_compile": (
        "optimization.compile.enabled=true under parallel.strategy='fsdp': the extra "
        "autograd.grad through a compiled FSDP2 backward has no parity test"
    ),
    "fsdp_fp16": (
        "FSDP precision fp16 (parallel.fsdp.mixed_precision or optimization.precision): the "
        "term gradients through a sharded GradScaler have no parity test (use float32 or bf16)"
    ),
    "deepspeed_backward_hooks": (
        "parallel.strategy='deepspeed' (any zero_stage, any world size): the engine hooks every "
        "autograd traversal of its graph, so the recorder's autograd.grad runs its backward "
        "prologue/epilogue; ZeRO-0 raises, ZeRO-1/2 reduce gradients mid-step then fail, ZeRO-1 "
        "with accumulation trains to different weights "
        "(tests/unit/infrastructure/distributed/test_gradient_conflict_deepspeed_cpu.py)"
    ),
    "unknown_strategy": "parallel.strategy is not one of none, dp, ddp, fsdp, deepspeed",
}


@dataclass(frozen=True)
class Admission:
    """The verdict: ``reason`` is None iff admitted; every rank measures, ``writer_rank`` writes."""

    admitted: bool
    reason: str | None
    writer_rank: int = WRITER_RANK


def _refuse(key: str) -> Admission:
    return Admission(admitted=False, reason=REASONS[key], writer_rank=WRITER_RANK)


_ADMIT = Admission(admitted=True, reason=None, writer_rank=WRITER_RANK)

#: FSDP sharding strategies with a two-rank gloo parity test (``_gradient_conflict_parity``).
_FSDP_ADMITTED = ("full_shard", "shard_grad_op", "no_shard")


def _fsdp(sharding: str | None, cpu_offload: bool, compile_: bool, fp16: bool) -> Admission:
    if sharding is None:
        return _refuse("fsdp_sharding_missing")
    if sharding not in _FSDP_ADMITTED:
        return _refuse(
            "fsdp_hybrid_shard" if sharding == "hybrid_shard" else "fsdp_sharding_unknown"
        )
    for key, on in (
        ("fsdp_cpu_offload", cpu_offload),
        ("fsdp_compile", compile_),
        ("fsdp_fp16", fp16),
    ):
        if on:
            return _refuse(key)
    return _ADMIT


def gradient_conflict_admissibility(
    *,
    strategy: str,
    static_graph: bool,
    sync_batch_norm: bool,
    module_compile: bool,
    fsdp_sharding: str | None,
    fsdp_cpu_offload: bool,
    fsdp_fp16: bool,
    tensor_parallel: int,
    pipeline_parallel: int,
    context_parallel: int,
    spatial_parallel: bool,
    world_size: int,
) -> Admission:
    """Admit or refuse. Order: world size; tensor, pipeline, context, spatial axes;
    sync_batch_norm; module_compile under multi-rank ddp/deepspeed; strategy (none, dp,
    ddp, fsdp, deepspeed, else unknown); under fsdp: sharding (missing, hybrid_shard,
    unknown), then cpu_offload, module_compile, fp16.

    ``static_graph`` is read only under ``ddp``; the ``fsdp_*`` flags only under ``fsdp``;
    ``module_compile`` under ``ddp``/``deepspeed`` with ``world_size > 1``, and under
    ``fsdp`` at any world size. Deepspeed is refused wholesale.
    """
    if world_size < 1:
        return _refuse("world_size")
    for key, size in (
        ("tensor_parallel", tensor_parallel),
        ("pipeline_parallel", pipeline_parallel),
        ("context_parallel", context_parallel),
    ):
        if size > 1:
            return _refuse(key)
    if spatial_parallel:
        return _refuse("spatial_parallel")
    if sync_batch_norm:
        return _refuse("sync_batch_norm")
    if module_compile and world_size > 1 and strategy in ("ddp", "deepspeed"):
        return _refuse("compile_multi_rank")

    def none_route() -> Admission:
        return _ADMIT if world_size == 1 else _refuse("none_multi_rank")

    def dp_route() -> Admission:
        return _refuse("dp")

    def ddp_route() -> Admission:
        return _refuse("ddp_static_graph") if static_graph else _ADMIT

    def fsdp_route() -> Admission:
        return _fsdp(fsdp_sharding, fsdp_cpu_offload, module_compile, fsdp_fp16)

    def deepspeed_route() -> Admission:
        return _refuse("deepspeed_backward_hooks")

    route = {
        "none": none_route,
        "dp": dp_route,
        "ddp": ddp_route,
        "fsdp": fsdp_route,
        "deepspeed": deepspeed_route,
    }.get(strategy)
    if route is None:
        return _refuse("unknown_strategy")
    return route()


def gradient_conflict_admission(config: Any, *, world_size: int) -> Admission:
    """The decision for the run's settings (``config.parallel``, ``config.optimization``)."""
    from spectramr.infrastructure.distributed.fsdp_wrap import resolve_fsdp_precision

    parallel, mesh = config.parallel, config.parallel.mesh
    fsdp = parallel.fsdp if parallel.strategy == "fsdp" else None
    precision = config.optimization.precision
    return gradient_conflict_admissibility(
        strategy=parallel.strategy,
        static_graph=parallel.static_graph,
        sync_batch_norm=parallel.sync_batch_norm,
        module_compile=config.optimization.compile.enabled,
        fsdp_sharding=fsdp.sharding_strategy if fsdp is not None else None,
        fsdp_cpu_offload=fsdp is not None and fsdp.cpu_offload,
        fsdp_fp16=fsdp is not None and resolve_fsdp_precision(fsdp, precision) == "fp16",
        tensor_parallel=mesh.tensor,
        pipeline_parallel=mesh.pipeline,
        context_parallel=mesh.context,
        spatial_parallel=mesh.spatial > 1,
        world_size=world_size,
    )


def single_process_admission(world_size: int) -> Admission:
    """The decision when no settings are given: ``strategy='none'``, nothing else on."""
    return gradient_conflict_admissibility(
        strategy="none", static_graph=False, sync_batch_norm=False, module_compile=False,
        fsdp_sharding=None, fsdp_cpu_offload=False, fsdp_fp16=False, tensor_parallel=1,
        pipeline_parallel=1, context_parallel=1, spatial_parallel=False, world_size=world_size,
    )  # fmt: skip


def unsafe_backward_modules(root: Any) -> list[str]:
    """What ``autograd.grad`` would run once per term in the scope: parameter or module
    backward hooks (FSDP2 registers neither: its hooks sit on forward inputs and outputs).

    Modules whose backward runs a collective are refused by their config key above:
    SyncBatchNorm exists only through ``parallel.sync_batch_norm``, and the spatial
    depth-split norms and halos only through ``parallel.mesh.spatial > 1``.
    """
    import torch

    found = [n for n, p in root.named_parameters() if p.requires_grad and p._backward_hooks]
    found += [
        f"{n or type(root).__name__} (module hook)"
        for n, m in root.named_modules()
        if m._backward_hooks or m._backward_pre_hooks
    ]
    glob = torch.nn.modules.module
    if glob._global_backward_hooks or glob._global_backward_pre_hooks:
        found.append("a global module backward hook")
    return found
