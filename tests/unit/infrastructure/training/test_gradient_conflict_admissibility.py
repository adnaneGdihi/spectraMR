"""The gradient-conflict admission table: one case per rule and per refused shape."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.base import ParallelismConfigSchema
from spectramr.config.schemas.optimization import CompileConfigSchema, PrecisionConfigSchema
from spectramr.infrastructure.training.gradient_conflict_admissibility import (
    REASONS,
    Admission,
    gradient_conflict_admissibility,
    gradient_conflict_admission,
    single_process_admission,
    unsafe_backward_modules,
)

pytestmark = pytest.mark.unit

_BASE = {
    "strategy": "none",
    "static_graph": False,
    "sync_batch_norm": False,
    "module_compile": False,
    "fsdp_sharding": None,
    "fsdp_cpu_offload": False,
    "fsdp_fp16": False,
    "tensor_parallel": 1,
    "pipeline_parallel": 1,
    "context_parallel": 1,
    "spatial_parallel": False,
    "world_size": 1,
}
_DS = {"strategy": "deepspeed", "world_size": 2}
_FSDP = {"strategy": "fsdp", "fsdp_sharding": "full_shard", "world_size": 2}


def _decide(**kw: object) -> Admission:
    return gradient_conflict_admissibility(**{**_BASE, **kw})  # type: ignore[arg-type]


ADMITTED = {
    "single_process": {},
    "ddp_one_rank": {"strategy": "ddp"},
    "ddp_two_ranks": {"strategy": "ddp", "world_size": 2},
    "fsdp_full_shard": _FSDP,
    "fsdp_shard_grad_op": {**_FSDP, "fsdp_sharding": "shard_grad_op"},
    "fsdp_no_shard": {**_FSDP, "fsdp_sharding": "no_shard"},
    "fsdp_one_rank": {**_FSDP, "world_size": 1},
    # Each knob is read only under its own strategy.
    "static_graph_ignored_off_ddp": {**_FSDP, "static_graph": True},
    "compile_single_process": {"module_compile": True},
    "compile_ddp_one_rank": {"strategy": "ddp", "module_compile": True},
    "fsdp_flags_ignored_off_fsdp": {
        "strategy": "ddp",
        "world_size": 2,
        "fsdp_sharding": "hybrid_shard",
        "fsdp_cpu_offload": True,
        "fsdp_fp16": True,
    },
}

REFUSED = {
    "world_size": {"world_size": 0},
    "tensor_parallel": {"strategy": "ddp", "tensor_parallel": 2, "world_size": 2},
    "pipeline_parallel": {"strategy": "ddp", "pipeline_parallel": 2, "world_size": 2},
    "context_parallel": {"strategy": "fsdp", "context_parallel": 2, "world_size": 2},
    "spatial_parallel": {"strategy": "ddp", "spatial_parallel": True, "world_size": 2},
    "sync_batch_norm": {"strategy": "ddp", "sync_batch_norm": True, "world_size": 2},
    "compile_multi_rank": {"strategy": "ddp", "module_compile": True, "world_size": 2},
    "none_multi_rank": {"world_size": 2},
    "dp": {"strategy": "dp"},
    "ddp_static_graph": {"strategy": "ddp", "static_graph": True, "world_size": 2},
    "fsdp_sharding_missing": {"strategy": "fsdp", "world_size": 2},
    "fsdp_hybrid_shard": {**_FSDP, "fsdp_sharding": "hybrid_shard"},
    "fsdp_sharding_unknown": {**_FSDP, "fsdp_sharding": "sharded_dreams"},
    "fsdp_cpu_offload": {**_FSDP, "fsdp_cpu_offload": True},
    "fsdp_compile": {**_FSDP, "module_compile": True},
    "fsdp_fp16": {**_FSDP, "fsdp_fp16": True},
    "deepspeed_backward_hooks": _DS,
    "unknown_strategy": {"strategy": "horovod", "world_size": 2},
}


@pytest.mark.parametrize("case", sorted(ADMITTED))
def test_admitted_shapes(case: str) -> None:
    assert _decide(**ADMITTED[case]) == Admission(admitted=True, reason=None, writer_rank=0)


@pytest.mark.parametrize("key", sorted(REFUSED))
def test_each_refused_shape_carries_its_own_reason(key: str) -> None:
    assert _decide(**REFUSED[key]) == Admission(admitted=False, reason=REASONS[key], writer_rank=0)


def test_every_reason_is_reachable_and_distinct() -> None:
    assert set(REFUSED) == set(REASONS)
    assert len(set(REASONS.values())) == len(REASONS)


@pytest.mark.parametrize(
    ("shape", "winner"),
    [
        ({"world_size": 0, "tensor_parallel": 2}, "world_size"),
        ({"strategy": "ddp", "tensor_parallel": 2, "pipeline_parallel": 2}, "tensor_parallel"),
        ({"strategy": "ddp", "pipeline_parallel": 2, "context_parallel": 2}, "pipeline_parallel"),
        ({"strategy": "ddp", "context_parallel": 2, "spatial_parallel": True}, "context_parallel"),
        (
            {"strategy": "ddp", "spatial_parallel": True, "sync_batch_norm": True},
            "spatial_parallel",
        ),
        ({"strategy": "ddp", "sync_batch_norm": True, "module_compile": True}, "sync_batch_norm"),
        ({**_DS, "module_compile": True}, "compile_multi_rank"),
        (
            {"strategy": "ddp", "world_size": 2, "module_compile": True, "static_graph": True},
            "compile_multi_rank",
        ),
        ({"strategy": "deepspeed", "world_size": 1}, "deepspeed_backward_hooks"),
        ({**_DS, "fsdp_sharding": "hybrid_shard"}, "deepspeed_backward_hooks"),
        ({**_DS, "sync_batch_norm": True}, "sync_batch_norm"),
        ({**_FSDP, "sync_batch_norm": True, "fsdp_sharding": "hybrid_shard"}, "sync_batch_norm"),
        ({**_FSDP, "fsdp_sharding": "hybrid_shard", "fsdp_cpu_offload": True}, "fsdp_hybrid_shard"),
        ({**_FSDP, "fsdp_cpu_offload": True, "module_compile": True}, "fsdp_cpu_offload"),
        ({**_FSDP, "module_compile": True, "fsdp_fp16": True}, "fsdp_compile"),
        ({**_FSDP, "world_size": 1, "module_compile": True}, "fsdp_compile"),
    ],
)
def test_the_first_refusal_in_order_wins(shape: dict, winner: str) -> None:
    assert _decide(**shape).reason == REASONS[winner]


def test_single_process_admission_is_strategy_none() -> None:
    assert single_process_admission(1).admitted
    assert single_process_admission(2).reason == REASONS["none_multi_rank"]


# ---- the adapter from the run's settings --------------------------------------------------


def _settings(block: dict, dtype: str | None = None, compile_: bool = False) -> SimpleNamespace:
    precision = PrecisionConfigSchema(enabled=dtype is not None, dtype=dtype)
    compiled = CompileConfigSchema(enabled=compile_)
    return SimpleNamespace(
        parallel=ParallelismConfigSchema.model_validate(block),
        optimization=SimpleNamespace(precision=precision, compile=compiled),
    )


@pytest.mark.parametrize(
    ("block", "world", "expected"),
    [
        ({}, 1, None),
        ({"strategy": "ddp"}, 1, None),
        ({"strategy": "ddp"}, 2, "compile_multi_rank"),
        ({"strategy": "deepspeed", "deepspeed": {"enabled": True, "zero_stage": 2}}, 2,
         "compile_multi_rank"),
        ({"strategy": "fsdp", "fsdp": {"enabled": True}}, 1, "fsdp_compile"),
    ],
)  # fmt: skip
def test_the_adapter_reads_optimization_compile(block: dict, world: int, expected) -> None:
    verdict = gradient_conflict_admission(_settings(block, compile_=True), world_size=world)
    assert verdict.reason == (None if expected is None else REASONS[expected])


def _ds(**kw: object) -> dict:
    return {"strategy": "deepspeed", "deepspeed": {"enabled": True, "zero_stage": 2, **kw}}


def _fsdp(**kw: object) -> dict:
    return {"strategy": "fsdp", "fsdp": {"enabled": True, **kw}}


@pytest.mark.parametrize(
    ("block", "dtype", "world", "expected"),
    [
        ({}, None, 1, None),
        ({"strategy": "ddp"}, None, 2, None),
        ({"strategy": "ddp"}, "float16", 2, None),  # GradScaler: the recorder reads its scale
        ({"strategy": "ddp", "static_graph": True}, None, 2, "ddp_static_graph"),
        ({"strategy": "ddp", "sync_batch_norm": True}, None, 2, "sync_batch_norm"),
        (_ds(), None, 2, "deepspeed_backward_hooks"),
        (_ds(), None, 1, "deepspeed_backward_hooks"),
        (_ds(), "float16", 2, "deepspeed_backward_hooks"),
        (_ds(zero_stage=0), None, 2, "deepspeed_backward_hooks"),
        (_ds(zero_stage=3), None, 2, "deepspeed_backward_hooks"),
        (_ds(compile={"enabled": True}), None, 2, "deepspeed_backward_hooks"),
        (_ds(offload_optimizer="cpu"), None, 2, "deepspeed_backward_hooks"),
        ({"strategy": "ddp", "mesh": {"tensor": 2}}, None, 4, "tensor_parallel"),
        ({"strategy": "ddp", "mesh": {"pipeline": 2}}, None, 4, "pipeline_parallel"),
        ({"strategy": "ddp", "mesh": {"context": 2}}, None, 4, "context_parallel"),
        ({"strategy": "ddp", "mesh": {"spatial": 2}}, None, 4, "spatial_parallel"),
        ({"strategy": "dp"}, None, 1, "dp"),
        (_fsdp(), None, 2, None),
        (_fsdp(sharding_strategy="shard_grad_op"), None, 2, None),
        (_fsdp(sharding_strategy="no_shard"), None, 2, None),
        (_fsdp(), "bfloat16", 2, None),
        (_fsdp(), "float16", 2, "fsdp_fp16"),
        (_fsdp(mixed_precision="fp16"), None, 2, "fsdp_fp16"),
        (_fsdp(mixed_precision="bf16"), "float16", 2, None),  # the fsdp block overrides
        (_fsdp(sharding_strategy="hybrid_shard"), None, 4, "fsdp_hybrid_shard"),
        (_fsdp(cpu_offload=True), None, 2, "fsdp_cpu_offload"),
    ],
)
def test_the_adapter_reads_the_real_schema(
    block: dict, dtype: str | None, world: int, expected: str | None
) -> None:
    verdict = gradient_conflict_admission(_settings(block, dtype), world_size=world)
    assert verdict.reason == (None if expected is None else REASONS[expected])


def test_the_adapter_ignores_the_fsdp_block_off_fsdp() -> None:
    """``parallel.fsdp`` carries defaults even when FSDP is off; only fsdp reads them."""
    cfg = _settings({"strategy": "ddp"}, "float16")
    assert gradient_conflict_admission(cfg, world_size=2).admitted


# ---- the module-level half ---------------------------------------------------------------


def test_parameter_and_module_hooks_are_listed() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].weight.register_hook(lambda g: g)
    model[1].register_full_backward_hook(lambda *_: None)
    assert unsafe_backward_modules(model) == ["0.weight", "1 (module hook)"]
